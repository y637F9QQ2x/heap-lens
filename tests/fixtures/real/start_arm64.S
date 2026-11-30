    .text
    .globl _start
_start:
    mov x29, #0
    mov x30, #0
    ldr x0, [sp]
    add x1, sp, #8
    bl main
    bl exit
    .section .note.GNU-stack,"",@progbits
