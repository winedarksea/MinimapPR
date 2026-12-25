#pragma once
// The S3 publisher uses BSD sockets, so the host's real ones stand in for lwIP.
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/uio.h>
// MSG_NOSIGNAL: lwIP has no SIGPIPE, so a dead peer must be an error return here.
inline ssize_t lwip_writev(int fd, const struct iovec* iov, int count) {
  struct msghdr message = {};
  message.msg_iov = const_cast<struct iovec*>(iov);
  message.msg_iovlen = static_cast<size_t>(count);
  return sendmsg(fd, &message, MSG_NOSIGNAL);
}
