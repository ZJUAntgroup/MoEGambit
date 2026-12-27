// CUDA Driver API only: no libtorch ABI dependency. Linux/POSIX FD transport.
#include <cuda.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
struct Allocation {
  uint64_t id;
  size_t size;
  CUmemGenericAllocationHandle handle;
};
std::mutex allocation_mutex;
std::mutex transport_mutex;
std::map<CUdeviceptr, Allocation> allocations;
std::atomic<uint64_t> next_id{0};
int owner_socket = -1;
thread_local std::string error;

void check(CUresult result) {
  if (result != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    throw std::runtime_error(text ? text : "CUDA driver error");
  }
}

void close_transport() {
  if (owner_socket >= 0) close(owner_socket);
  owner_socket = -1;
}

void send_all(int sock, const char* data, size_t size) {
  while (size) {
    const auto sent = send(sock, data, size, MSG_NOSIGNAL);
    if (sent < 0 && errno == EINTR) continue;
    if (sent <= 0) throw std::runtime_error("keeper send failed");
    data += sent;
    size -= sent;
  }
}

void exchange(const std::string& message, const char* body = nullptr, size_t bytes = 0,
              int fd = -1, bool retiring = false) {
  std::lock_guard<std::mutex> guard(transport_mutex);
  const int sock = owner_socket;
  if (sock < 0) {
    if (retiring) return;
    throw std::runtime_error("keeper connection is closed");
  }
  try {
    iovec parts[]{
        {const_cast<char*>(message.data()), message.size()},
        {const_cast<char*>(body), bytes},
    };
    msghdr msg{};
    msg.msg_iov = parts;
    msg.msg_iovlen = bytes ? 2 : 1;
    alignas(cmsghdr) char ancillary[CMSG_SPACE(sizeof(int))]{};
    if (fd >= 0) {
      msg.msg_control = ancillary;
      msg.msg_controllen = sizeof(ancillary);
      cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
      cmsg->cmsg_level = SOL_SOCKET;
      cmsg->cmsg_type = SCM_RIGHTS;
      cmsg->cmsg_len = CMSG_LEN(sizeof(int));
      std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(fd));
    }
    ssize_t sent;
    do {
      sent = sendmsg(sock, &msg, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent <= 0) throw std::runtime_error("keeper send failed");
    size_t offset = sent;
    if (offset < message.size()) {
      send_all(sock, message.data() + offset, message.size() - offset);
      offset = message.size();
    }
    const size_t body_sent = offset - message.size();
    if (body_sent < bytes) send_all(sock, body + body_sent, bytes - body_sent);
    char ack;
    ssize_t received;
    do {
      received = recv(sock, &ack, 1, 0);
    } while (received < 0 && errno == EINTR);
    if (received != 1) throw std::runtime_error("keeper ACK unavailable");
    if (ack != '1') throw std::runtime_error("keeper rejected request; inspect keeper log");
  } catch (...) {
    close_transport();
    throw;
  }
}
}  // namespace

extern "C" {
const char* vmm_error() { return error.c_str(); }

int vmm_configure(const char* path) {
  std::scoped_lock guard(transport_mutex, allocation_mutex);
  sockaddr_un address{};
  if (owner_socket >= 0 || !allocations.empty() ||
      std::strlen(path) >= sizeof(address.sun_path)) {
    error = "invalid or already configured keeper connection";
    return -1;
  }
  owner_socket = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (owner_socket < 0) {
    error = std::strerror(errno);
    return -1;
  }
  const timeval timeout{120, 0};
  address.sun_family = AF_UNIX;
  std::strcpy(address.sun_path, path);
  if (setsockopt(owner_socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
      setsockopt(owner_socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout))) {
    error = std::strerror(errno);
    close_transport();
    return -1;
  }
  if (connect(owner_socket, reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
    const int failure = errno;
    error = std::strerror(failure);
    close_transport();
    return failure == ENOENT || failure == ECONNREFUSED ? 1 : -1;
  }
  return 0;
}

int vmm_request(const char* header, const char* body, size_t size) {
  try {
    exchange(std::string(header) + "\n", body, size);
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return -1; }
}

void vmm_disconnect() {
  std::lock_guard<std::mutex> guard(transport_mutex);
  close_transport();
}

void* vmm_malloc(ssize_t requested, int device, void*) {
  CUdeviceptr ptr = 0;
  CUmemGenericAllocationHandle handle = 0;
  size_t size = 0;
  bool mapped = false;
  int fd = -1;
  try {
    if (requested <= 0) throw std::runtime_error("invalid allocation size");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdevice local;
    check(cuDeviceGet(&local, device));
    prop.location.id = local;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    int rdma = 0;
    check(cuDeviceGetAttribute(&rdma, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, local));
    prop.allocFlags.gpuDirectRDMACapable = rdma ? 1 : 0;
    size_t granularity;
    check(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size = (static_cast<size_t>(requested) + granularity - 1) / granularity * granularity;
    check(cuMemCreate(&handle, size, &prop, 0));
    check(cuMemAddressReserve(&ptr, size, 0, 0, 0));
    check(cuMemMap(ptr, size, 0, handle, 0));
    mapped = true;
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(cuMemSetAccess(ptr, size, &access, 1));
    check(cuMemExportToShareableHandle(&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed) + 1;
    exchange("ALLOC " + std::to_string(id) + " " + std::to_string(size) + " " +
                 std::to_string(device) + "\n", nullptr, 0, fd);
    // No training code can see this pointer before the independent import ACK.
    close(fd);
    fd = -1;
    {
      std::lock_guard<std::mutex> guard(allocation_mutex);
      allocations.emplace(ptr, Allocation{id, size, handle});
    }
    return reinterpret_cast<void*>(ptr);
  } catch (const std::exception& exc) {
    error = exc.what();
    std::fprintf(stderr, "[VMM-CKPT] allocation failed: %s\n", error.c_str());
    if (fd >= 0) close(fd);
    if (mapped) cuMemUnmap(ptr, size);
    if (ptr) cuMemAddressFree(ptr, size);
    if (handle) cuMemRelease(handle);
    return nullptr;
  }
}

void vmm_free(void* value, ssize_t, int, void*) {
  const auto ptr = reinterpret_cast<CUdeviceptr>(value);
  Allocation allocation;
  {
    std::lock_guard<std::mutex> guard(allocation_mutex);
    auto it = allocations.find(ptr);
    if (it == allocations.end()) return;
    allocation = it->second;
    allocations.erase(it);
  }
  try {
    exchange("RETIRE " + std::to_string(allocation.id) + "\n", nullptr, 0, -1, true);
  } catch (const std::exception& exc) {
    // Keeper retains its reference until expiry if communication fails.
    std::fprintf(stderr, "[VMM-CKPT] retire failed: %s\n", exc.what());
  }
  cuMemUnmap(ptr, allocation.size);
  cuMemAddressFree(ptr, allocation.size);
  cuMemRelease(allocation.handle);
}

int vmm_locate(uint64_t pointer, uint64_t span, uint64_t* id, uint64_t* offset) {
  std::lock_guard<std::mutex> guard(allocation_mutex);
  auto it = allocations.upper_bound(pointer);
  if (it == allocations.begin()) return -1;
  --it;
  uint64_t delta = pointer - it->first;
  if (delta > it->second.size || span > it->second.size - delta) return -1;
  *id = it->second.id;
  *offset = delta;
  return 0;
}

// Keeper-only entry points, each operating in its own primary CUDA context.
int vmm_init(int device) {
  try {
    check(cuInit(0));
    CUcontext context;
    CUdevice local;
    check(cuDeviceGet(&local, device));
    check(cuDevicePrimaryCtxRetain(&context, local));
    check(cuCtxSetCurrent(context));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return -1; }
}

int vmm_import(int fd, uint64_t size, int device, uint64_t* pointer, uint64_t* handle_out) {
  CUdeviceptr ptr = 0;
  CUmemGenericAllocationHandle handle = 0;
  bool mapped = false;
  try {
    // POSIX FD is encoded as the pointer value, not a pointer to an int.
    check(cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(static_cast<intptr_t>(fd)),
                                       CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    check(cuMemAddressReserve(&ptr, size, 0, 0, 0));
    check(cuMemMap(ptr, size, 0, handle, 0));
    mapped = true;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdevice local;
    check(cuDeviceGet(&local, device));
    access.location.id = local;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    check(cuMemSetAccess(ptr, size, &access, 1));
    *pointer = ptr;
    *handle_out = handle;
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    if (mapped) cuMemUnmap(ptr, size);
    if (ptr) cuMemAddressFree(ptr, size);
    if (handle) cuMemRelease(handle);
    return -1;
  }
}

int vmm_release(uint64_t pointer, uint64_t size, uint64_t handle) {
  try {
    check(cuMemUnmap(pointer, size));
    check(cuMemAddressFree(pointer, size));
    check(cuMemRelease(handle));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return -1; }
}

int vmm_read_batch(const uint64_t* pointers, const uint64_t* sizes,
                   const uint64_t* offsets, uint64_t count, uint64_t bytes,
                   void** host_out) {
  CUstream stream = nullptr;
  void* host = nullptr;
  bool pending = false;
  try {
    for (uint64_t index = 0; index < count; ++index) {
      if (offsets[index] > bytes || sizes[index] > bytes - offsets[index])
        throw std::runtime_error("Invalid pinned staging range");
    }
    check(cuMemHostAlloc(&host, bytes, 0));
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    pending = true;
    for (uint64_t index = 0; index < count; ++index) {
      check(cuMemcpyDtoHAsync(static_cast<char*>(host) + offsets[index],
                             pointers[index], sizes[index], stream));
    }
    check(cuStreamSynchronize(stream));
    pending = false;
    check(cuStreamDestroy(stream));
    *host_out = host;
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    // A driver error/timeout does not prove that DMA stopped. Keep both alive
    // until keeper termination; never release source mappings after this error.
    if (!pending) {
      if (stream) cuStreamDestroy(stream);
      if (host) cuMemFreeHost(host);
    }
    return -1;
  }
}

int vmm_read(uint64_t pointer, uint64_t size, void** host_out) {
  const uint64_t offset = 0;
  return vmm_read_batch(&pointer, &size, &offset, 1, size, host_out);
}

int vmm_free_host(void* pointer) {
  try { check(cuMemFreeHost(pointer)); return 0; }
  catch (const std::exception& exc) { error = exc.what(); return -1; }
}
}  // extern "C"

// The replacement owns the destination. Finish reads before releasing the mapping.
extern "C" int vmm_copy_device(uint64_t dst, uint64_t src, uint64_t bytes) {
  try {
    check(cuMemcpyDtoD(dst, src, bytes));
    check(cuStreamSynchronize(nullptr));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return -1; }
}

extern "C" int vmm_enqueue_device(uint64_t dst, uint64_t src, uint64_t bytes,
                                  uint64_t stream) {
  try {
    check(cuMemcpyDtoDAsync(dst, src, bytes, reinterpret_cast<CUstream>(stream)));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return -1; }
}
