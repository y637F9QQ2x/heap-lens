    .text
    .globl _start
_start:
    lg %r2,0(%r15)
    la %r3,8(%r15)
    aghi %r15,-160
    xc 0(8,%r15),0(%r15)
    brasl %r14,main
    brasl %r14,exit
    .section .note.GNU-stack,"",@progbits
