// Test-only LD_PRELOAD. Fail the TCP data listener after P2P RPC is listening.
// No fault hooks or environment checks are installed in the production SDK.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <unistd.h>

int listen(int fd, int backlog) {
    static atomic_int calls;
    if (atomic_fetch_add(&calls, 1) == 1) {
        const char message[] = "injected TCP listen failure\n";
        write(STDERR_FILENO, message, sizeof(message) - 1);
        errno = EADDRINUSE;
        return -1;
    }
    int (*real_listen)(int, int) = dlsym(RTLD_NEXT, "listen");
    return real_listen(fd, backlog);
}
