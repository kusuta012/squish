#pragma once
#include <stddef.h>
void *malloc(size_t n);
void free(void *p);
#define EXIT_FAILURE 1
_Noreturn void exit(int code);
