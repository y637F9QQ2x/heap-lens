    .text
    .globl _start
_start:
    xor %rbp, %rbp
    mov (%rsp), %rdi
    lea 8(%rsp), %rsi
    and $-16, %rsp
    call main
    mov %eax, %edi
    call exit
    hlt
    .section .note.GNU-stack,"",@progbits
