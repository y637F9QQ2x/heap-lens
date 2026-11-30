    .text
    .globl _start
    .arm
_start:
    mov fp, #0
    mov lr, #0
    ldr r0, [sp]
    add r1, sp, #4
    bl main
    bl exit
    .section .note.GNU-stack,"",%progbits
