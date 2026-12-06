// Compila SOLO este fichero para gfx701; pc/add_kernel.py lo añade a kernels.bin.
// Sin common.h a proposito: asi el objeto contiene unicamente fwht4096 y no 15 kernels duplicados.

typedef unsigned int uint;

#define LID __builtin_amdgcn_workitem_id_x()
#define GID __builtin_amdgcn_workgroup_id_x()
#define BARRIER()                                                    \
    do {                                                             \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");       \
        __builtin_amdgcn_s_barrier();                                \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");       \
    } while (0)

#include "fwht.h"
