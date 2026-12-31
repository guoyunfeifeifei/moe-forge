; moe-forge x86-64 AVX2/FMA quantized GEMV kernels (Windows x64 ABI, NASM)
default rel
bits 64

section .rodata align=32
align 32
mask0F: times 32 db 0x0F
align 32
mask03: times 32 db 0x03
align 32
mask0C: times 32 db 0x0C
align 32
mask30: times 32 db 0x30
align 32
maskC0: times 32 db 0xC0
align 4
c32f:   dd 32.0

align 32
c3F:    times 32 db 0x3F
align 32
c0F:    times 32 db 0x0F
align 32
cC0:    times 32 db 0xC0
align 32
cF0:    times 32 db 0xF0


; Q5_K / IQ4_XS constants
align 16
q5_mask_loA:  db 0x3F,0x3F,0x3F,0x3F, 0,0,0,0, 0,0,0,0, 0,0,0,0
q5_mask_loB:  db 0,0,0,0, 0x3F,0x3F,0x3F,0x3F, 0,0,0,0, 0,0,0,0
q5_shuf_C_hi: db 0x80,0x80,0x80,0x80, 8,9,10,11, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
q5_shuf_A_hi: db 0x80,0x80,0x80,0x80, 0,1,2,3, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
q5_shuf_B_hi: db 0x80,0x80,0x80,0x80, 4,5,6,7, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
q5_shuf_B_lo: db 4,5,6,7, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80
align 32
q5_sixteen: times 32 db 0x10
q5_bits:    db 1,2,4,8,16,32,64,128
align 32
c_ones16:   times 16 dw 1
align 32
c_sixteen_b: times 32 db 0x10

align 32
iq4_lut:    db 0x81,0x98,0xAD,0xBF,0xCF,0xDD,0xEA,0xF6,1,13,25,38,53,69,89,113
align 32
iq4_shifts: dd 0,2,4,6,8,10,12,14
align 32
iq4_mask3:  times 8 dd 3
align 32
c32f8:      times 8 dd 32.0

section .text


%macro PROLOGUE 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 392
    vmovdqu [rsp+32],  ymm6
    vmovdqu [rsp+64],  ymm7
    vmovdqu [rsp+96],  ymm8
    vmovdqu [rsp+128], ymm9
    vmovdqu [rsp+160], ymm10
    vmovdqu [rsp+192], ymm11
    vmovdqu [rsp+224], ymm12
    vmovdqu [rsp+256], ymm13
    vmovdqu [rsp+288], ymm14
    vmovdqu [rsp+320], ymm15
%endmacro

%macro EPILOGUE 0
    vmovdqu ymm6,  [rsp+32]
    vmovdqu ymm7,  [rsp+64]
    vmovdqu ymm8,  [rsp+96]
    vmovdqu ymm9,  [rsp+128]
    vmovdqu ymm10, [rsp+160]
    vmovdqu ymm11, [rsp+192]
    vmovdqu ymm12, [rsp+224]
    vmovdqu ymm13, [rsp+256]
    vmovdqu ymm14, [rsp+288]
    vmovdqu ymm15, [rsp+320]
    add rsp, 392
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro

%macro HSUM_PS 0
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps xmm0, xmm0, xmm1
%endmacro

; ============================================================================
; gemv_q4k_f32(rcx=w, rdx=x, r8=sx, r9=y, [rsp+40]=n_in, [rsp+48]=n_out)
; ============================================================================
global gemv_q4k_f32
gemv_q4k_f32:
    mov rax, [rsp+40]
    mov r11, [rsp+48]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE
    mov rdi, rcx
    mov rsi, rdx
    mov eax, 0x0F0F0F0F
    vmovd xmm14, eax
    vpbroadcastd ymm14, xmm14
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps xmm6, xmm6, xmm6
    mov r14, r10
    mov r15, rsi
    mov rbx, r8
.block_loop:
    movzx eax, word [rdi]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vshufps xmm1, xmm1, xmm1, 0
    movzx eax, word [rdi+2]
    vmovd xmm2, eax
    vcvtph2ps xmm2, xmm2
    vshufps xmm2, xmm2, xmm2, 0
    %assign j 0
    %rep 4
      movzx eax, byte [rdi + 4 + j]
      and eax, 63
      vcvtsi2ss xmm3, xmm3, eax
      vmulss xmm3, xmm3, xmm1
      vmovss [rsp + 4*j], xmm3
      movzx eax, byte [rdi + 8 + j]
      and eax, 63
      vcvtsi2ss xmm4, xmm4, eax
      vmulss xmm4, xmm4, xmm2
      vfmadd231ss xmm6, xmm4, [rbx + 4*j]
      %assign j j+1
    %endrep
    %assign j 4
    %rep 4
      movzx eax, byte [rdi + 8 + j]
      mov edx, eax
      and eax, 0x0F
      shr edx, 4
      movzx ecx, byte [rdi + j]
      shr ecx, 6
      shl ecx, 4
      or eax, ecx
      vcvtsi2ss xmm3, xmm3, eax
      vmulss xmm3, xmm3, xmm1
      vmovss [rsp + 4*j], xmm3
      movzx ecx, byte [rdi + 4 + j]
      shr ecx, 6
      shl ecx, 4
      or edx, ecx
      vcvtsi2ss xmm4, xmm4, edx
      vmulss xmm4, xmm4, xmm2
      vfmadd231ss xmm6, xmm4, [rbx + 4*j]
      %assign j j+1
    %endrep
    %assign g 0
    %rep 4
      vmovdqu ymm2, [rdi + 16 + g*32]
      vpand ymm3, ymm2, ymm14
      vpsrlw ymm4, ymm2, 4
      vpand ymm4, ymm4, ymm14
      vbroadcastss ymm7, [rsp + 8*g]
      vpmovzxbd ymm1, xmm3
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm0, ymm1, [r15 + (2*g)*128]
      vpsrldq xmm11, xmm3, 8
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm8, ymm1, [r15 + (2*g)*128 + 32]
      vextracti128 xmm11, ymm3, 1
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm9, ymm1, [r15 + (2*g)*128 + 64]
      vpsrldq xmm11, xmm11, 8
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm10, ymm1, [r15 + (2*g)*128 + 96]
      vbroadcastss ymm7, [rsp + 8*g + 4]
      vpmovzxbd ymm1, xmm4
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm0, ymm1, [r15 + (2*g+1)*128]
      vpsrldq xmm11, xmm4, 8
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm8, ymm1, [r15 + (2*g+1)*128 + 32]
      vextracti128 xmm11, ymm4, 1
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm9, ymm1, [r15 + (2*g+1)*128 + 64]
      vpsrldq xmm11, xmm11, 8
      vpmovzxbd ymm1, xmm11
      vcvtdq2ps ymm1, ymm1
      vmulps ymm1, ymm1, ymm7
      vfmadd231ps ymm10, ymm1, [r15 + (2*g+1)*128 + 96]
      %assign g g+1
    %endrep
    add rdi, 144
    add r15, 1024
    add rbx, 32
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm8
    vaddps ymm9, ymm9, ymm10
    vaddps ymm0, ymm0, ymm9
    HSUM_PS
    vsubss xmm0, xmm0, xmm6
    vmovss [r9], xmm0
    add r9, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE
.early:
    ret

; ============================================================================
; gemv_q6k_f32(rcx=w, rdx=x, r8=y, r9=n_in, [rsp+40]=n_out)
; ============================================================================
; Q6_CONSUME: acc, qxmm, sclo, schi, xoff(bytes) ; uses ymm5 as q (low xmm5), ymm13, ymm14, ymm15
%macro Q6_CONSUME 5
    vbroadcastss ymm14, [rsp + 4*(%3)]
    vpmovzxbd ymm13, %2
    vcvtdq2ps ymm13, ymm13
    vsubps ymm13, ymm13, ymm11
    vmulps ymm13, ymm13, ymm14
    vfmadd231ps %1, ymm13, [r12 + %5]
    vpsrldq xmm15, %2, 8
    vpmovzxbd ymm13, xmm15
    vcvtdq2ps ymm13, ymm13
    vsubps ymm13, ymm13, ymm11
    vmulps ymm13, ymm13, ymm14
    vfmadd231ps %1, ymm13, [r12 + %5 + 32]
    vbroadcastss ymm14, [rsp + 4*(%4)]
    vextracti128 xmm15, ymm5, 1
    vpmovzxbd ymm13, xmm15
    vcvtdq2ps ymm13, ymm13
    vsubps ymm13, ymm13, ymm11
    vmulps ymm13, ymm13, ymm14
    vfmadd231ps %1, ymm13, [r12 + %5 + 64]
    vpsrldq xmm15, xmm15, 8
    vpmovzxbd ymm13, xmm15
    vcvtdq2ps ymm13, ymm13
    vsubps ymm13, ymm13, ymm11
    vmulps ymm13, ymm13, ymm14
    vfmadd231ps %1, ymm13, [r12 + %5 + 96]
%endmacro

%macro Q6_HALF 1 ; h = 0 or 1
    movzx eax, word [rdi + 208]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vshufps xmm1, xmm1, xmm1, 0
    %assign k 0
    %rep 8
      movsx eax, byte [rdi + 192 + (%1)*8 + k]
      vcvtsi2ss xmm3, xmm3, eax
      vmulss xmm3, xmm3, xmm1
      vmovss [rsp + 4*k], xmm3
      %assign k k+1
    %endrep
    vmovdqu ymm2, [rdi + (%1)*64]          ; ql_lo (bytes 0..31 / 64..95)
    vmovdqu ymm3, [rdi + (%1)*64 + 32]     ; ql_hi
    vmovdqu ymm4, [rdi + 128 + (%1)*32]    ; qh
    lea r12, [r15 + (%1)*512]
    ; q1
    vmovdqu ymm15, [rel mask03]
    vpand ymm5, ymm2, ymm10
    vpand ymm12, ymm4, ymm15
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6_CONSUME ymm0, xmm5, 0, 1, 0
    ; q2
    vmovdqu ymm15, [rel mask0C]
    vpand ymm5, ymm3, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 2
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6_CONSUME ymm7, xmm5, 2, 3, 128
    ; q3
    vmovdqu ymm15, [rel mask30]
    vpsrlw ymm5, ymm2, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 4
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6_CONSUME ymm8, xmm5, 4, 5, 256
    ; q4
    vmovdqu ymm15, [rel maskC0]
    vpsrlw ymm5, ymm3, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 6
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6_CONSUME ymm9, xmm5, 6, 7, 384
%endmacro

global gemv_q6k_f32
gemv_q6k_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE
    mov rdi, rcx
    mov rsi, rdx
    vmovdqu ymm10, [rel mask0F]
    vbroadcastss ymm11, [rel c32f]
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm7, ymm7, ymm7
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    mov r14, r10
    mov r15, rsi
.block_loop:
    Q6_HALF 0
    Q6_HALF 1
    add rdi, 210
    add r15, 1024
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm7
    vaddps ymm8, ymm8, ymm9
    vaddps ymm0, ymm0, ymm8
    HSUM_PS
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE
.early:
    ret

; ============================================================================
; gemv_q8_0_f32(rcx=w, rdx=x, r8=y, r9=n_in, [rsp+40]=n_out)
; ============================================================================
global gemv_q8_0_f32
gemv_q8_0_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 5
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE
    mov rdi, rcx
    mov rsi, rdx
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    mov r14, r10
    mov r15, rsi
.block_loop:
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
    vmovdqu xmm2, [rdi+2]
    vpmovsxbd ymm1, xmm2
    vcvtdq2ps ymm1, ymm1
    vmulps ymm1, ymm1, ymm4
    vfmadd231ps ymm0, ymm1, [r15]
    vpsrldq xmm2, xmm2, 8
    vpmovsxbd ymm1, xmm2
    vcvtdq2ps ymm1, ymm1
    vmulps ymm1, ymm1, ymm4
    vfmadd231ps ymm0, ymm1, [r15+32]
    vmovdqu xmm2, [rdi+18]
    vpmovsxbd ymm1, xmm2
    vcvtdq2ps ymm1, ymm1
    vmulps ymm1, ymm1, ymm4
    vfmadd231ps ymm0, ymm1, [r15+64]
    vpsrldq xmm2, xmm2, 8
    vpmovsxbd ymm1, xmm2
    vcvtdq2ps ymm1, ymm1
    vmulps ymm1, ymm1, ymm4
    vfmadd231ps ymm0, ymm1, [r15+96]
    add rdi, 34
    add r15, 128
    dec r14
    jnz .block_loop
    HSUM_PS
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE
.early:
    ret

; ============================================================================
; gemv_bf16_f32(rcx=w, rdx=x, r8=y, r9=n_in, [rsp+40]=n_out)  n_in multiple of 32
; ============================================================================
global gemv_bf16_f32
gemv_bf16_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 5
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE
    mov rdi, rcx
    mov rsi, rdx
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    mov r14, r10
    mov r15, rsi
.block_loop:
    vmovdqu xmm2, [rdi]
    vpmovzxwd ymm1, xmm2
    vpslld ymm1, ymm1, 16
    vfmadd231ps ymm0, ymm1, [r15]
    vmovdqu xmm2, [rdi+16]
    vpmovzxwd ymm1, xmm2
    vpslld ymm1, ymm1, 16
    vfmadd231ps ymm0, ymm1, [r15+32]
    vmovdqu xmm2, [rdi+32]
    vpmovzxwd ymm1, xmm2
    vpslld ymm1, ymm1, 16
    vfmadd231ps ymm0, ymm1, [r15+64]
    vmovdqu xmm2, [rdi+48]
    vpmovzxwd ymm1, xmm2
    vpslld ymm1, ymm1, 16
    vfmadd231ps ymm0, ymm1, [r15+96]
    add rdi, 64
    add r15, 128
    dec r14
    jnz .block_loop
    HSUM_PS
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE
.early:
    ret

; ============================================================================
; Integer-dot kernels: Q4_K / Q6_K weights x Q8_K activations
;   gemv_q4k_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
;   gemv_q6k_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
; Q8KAct layout: qs[256] @0, d @256, bs16[16] @260, bs32[8] @324, stride 384
; ============================================================================
%macro PROLOGUE_Q8K 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 424
    vmovdqu [rsp+64],  ymm6
    vmovdqu [rsp+96],  ymm7
    vmovdqu [rsp+128], ymm8
    vmovdqu [rsp+160], ymm9
    vmovdqu [rsp+192], ymm10
    vmovdqu [rsp+224], ymm11
    vmovdqu [rsp+256], ymm12
    vmovdqu [rsp+288], ymm13
    vmovdqu [rsp+320], ymm14
    vmovdqu [rsp+352], ymm15
%endmacro

%macro EPILOGUE_Q8K 0
    vmovdqu ymm6,  [rsp+64]
    vmovdqu ymm7,  [rsp+96]
    vmovdqu ymm8,  [rsp+128]
    vmovdqu ymm9,  [rsp+160]
    vmovdqu ymm10, [rsp+192]
    vmovdqu ymm11, [rsp+224]
    vmovdqu ymm12, [rsp+256]
    vmovdqu ymm13, [rsp+288]
    vmovdqu ymm14, [rsp+320]
    vmovdqu ymm15, [rsp+352]
    add rsp, 424
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro

; ============================================================================
; Integer-dot kernels: Q4_K / Q6_K weights x Q8_K activations
;   gemv_q4k_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
;   gemv_q6k_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
; Q8KAct layout: qs[256] @0, d @256, bs16[16] @260, bs32[8] @324, stride 384
; ============================================================================
%macro PROLOGUE_Q8K 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 424
    vmovdqu [rsp+64],  ymm6
    vmovdqu [rsp+96],  ymm7
    vmovdqu [rsp+128], ymm8
    vmovdqu [rsp+160], ymm9
    vmovdqu [rsp+192], ymm10
    vmovdqu [rsp+224], ymm11
    vmovdqu [rsp+256], ymm12
    vmovdqu [rsp+288], ymm13
    vmovdqu [rsp+320], ymm14
    vmovdqu [rsp+352], ymm15
%endmacro

%macro EPILOGUE_Q8K 0
    vmovdqu ymm6,  [rsp+64]
    vmovdqu ymm7,  [rsp+96]
    vmovdqu ymm8,  [rsp+128]
    vmovdqu ymm9,  [rsp+160]
    vmovdqu ymm10, [rsp+192]
    vmovdqu ymm11, [rsp+224]
    vmovdqu ymm12, [rsp+256]
    vmovdqu ymm13, [rsp+288]
    vmovdqu ymm14, [rsp+320]
    vmovdqu ymm15, [rsp+352]
    add rsp, 424
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro


; horizontal sum of an arbitrary ymm register into xmm15 (clobbers xmm14, xmm15)
%macro HSUM_Y 2
    vextractf128 xmm15, %1, 1
    vaddps xmm15, xmm15, %2
    vpermilps xmm14, xmm15, 0x4E
    vaddps xmm15, xmm15, xmm14
    vpermilps xmm14, xmm15, 0xB1
    vaddps xmm15, xmm15, xmm14
%endmacro

; ---------------------------------------------------------------- Q4_K x Q8_K
; SIMD scale decode: bytes A=q[0..3], B=q[4..7], C=q[8..11]
;   sc[0..3] = A & 63 ; sc[4..7] = (C & 15) | ((A & 0xC0) >> 2)
;   mc[0..3] = B & 63 ; mc[4..7] = ((C & 0xF0) >> 4) | ((B & 0xC0) >> 2)
global gemv_q4k_q8k_f32
gemv_q4k_q8k_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE_Q8K
    mov rdi, rcx
    mov rsi, rdx
    mov eax, 0x0F0F0F0F
    vmovd xmm10, eax
    vpbroadcastd ymm10, xmm10
    mov eax, 0x00010001
    vmovd xmm11, eax
    vpbroadcastd ymm11, xmm11
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm7, ymm7, ymm7
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm6, ymm6, ymm6
    mov r14, r10
    mov r15, rsi
.block_loop:
    prefetcht0 [rdi+144]
    prefetcht0 [rdi+288]
    prefetcht0 [rdi+288]
    prefetcht0 [rdi+432]
    ; ---- SIMD scale decode ----
    vmovdqu xmm4, [rdi+4]
    vpand   xmm5, xmm4, [c3F]
    vpand   xmm1, xmm4, [c0F]
    vpand   xmm2, xmm4, [cC0]
    vpand   xmm3, xmm4, [cF0]
    vpsrld  xmm2, xmm2, 2
    vpsrld  xmm3, xmm3, 4
    vpshufd xmm12, xmm5, 0x00
    vpshufd xmm13, xmm1, 0xAA
    vpshufd xmm14, xmm2, 0x00
    vpor    xmm13, xmm13, xmm14
    vpblendd xmm12, xmm12, xmm13, 0x2
    vpshufd xmm15, xmm5, 0x55
    vpshufd xmm13, xmm3, 0xAA
    vpshufd xmm14, xmm2, 0x55
    vpor    xmm13, xmm13, xmm14
    vpblendd xmm15, xmm15, xmm13, 0x2
    movzx eax, word [rdi]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    movzx eax, word [rdi+2]
    vmovd xmm2, eax
    vcvtph2ps xmm2, xmm2
    vmovss xmm3, [r15+256]
    vmulss xmm1, xmm1, xmm3
    vmulss xmm2, xmm2, xmm3
    vpmovzxbd ymm12, xmm12
    vcvtdq2ps ymm12, ymm12
    vbroadcastss ymm14, xmm1
    vmulps ymm12, ymm12, ymm14
    vmovups [rsp+0], ymm12
    vpmovzxbd ymm15, xmm15
    vcvtdq2ps ymm15, ymm15
    vbroadcastss ymm14, xmm2
    vmulps ymm15, ymm15, ymm14
    vfmadd231ps ymm6, ymm15, [r15+324]
    ; ---- 4 x 64 weights ----
    %assign g 0
    %rep 4
      vmovdqu ymm2, [rdi + 16 + g*32]
      vpand ymm3, ymm2, ymm10
      vpsrlw ymm4, ymm2, 4
      vpand ymm4, ymm4, ymm10
      vpmaddubsw ymm5, ymm3, [r15 + (2*g)*32]
      vpmaddwd ymm5, ymm5, ymm11
      vcvtdq2ps ymm5, ymm5
      vbroadcastss ymm13, [rsp + 8*g]
      %if (g % 2) == 0
        vfmadd231ps ymm0, ymm5, ymm13
      %else
        vfmadd231ps ymm8, ymm5, ymm13
      %endif
      vpmaddubsw ymm5, ymm4, [r15 + (2*g+1)*32]
      vpmaddwd ymm5, ymm5, ymm11
      vcvtdq2ps ymm5, ymm5
      vbroadcastss ymm13, [rsp + 8*g + 4]
      %if (g % 2) == 0
        vfmadd231ps ymm7, ymm5, ymm13
      %else
        vfmadd231ps ymm9, ymm5, ymm13
      %endif
      %assign g g+1
    %endrep
    add rdi, 144
    add r15, 384
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm7
    vaddps ymm8, ymm8, ymm9
    vaddps ymm0, ymm8, ymm0
    HSUM_PS
    HSUM_Y ymm6, xmm6
    vsubss xmm0, xmm0, xmm15
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE_Q8K
.early:
    ret

; ---------------------------------------------------------------- Q6_K x Q8_K
; consume q6 bytes in ymm5 against q8 at [r15 + q8off]; scales at [rsp + 32*idx]
%macro Q6K_Q8K_CONSUME 5 ; acc, idx_lo, idx_hi, q8off, tmp
    vpmaddubsw %5, ymm5, [r15 + %4]
    vpmaddwd %5, %5, ymm11
    vcvtdq2ps %5, %5
    vbroadcastss xmm13, [rsp + 4*(%2)]
    vbroadcastss xmm14, [rsp + 4*(%3)]
    vinsertf128 ymm13, ymm13, xmm14, 1
    vfmadd231ps %1, %5, ymm13
%endmacro

global gemv_q6k_q8k_f32
gemv_q6k_q8k_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE_Q8K
    mov rdi, rcx
    mov rsi, rdx
    mov eax, 0x0F0F0F0F
    vmovd xmm10, eax
    vpbroadcastd ymm10, xmm10
    mov eax, 0x00010001
    vmovd xmm11, eax
    vpbroadcastd ymm11, xmm11
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm7, ymm7, ymm7
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm6, ymm6, ymm6
    mov r14, r10
    mov r15, rsi
.block_loop:
    prefetcht0 [rdi+210]
    prefetcht0 [rdi+420]
    prefetcht0 [rdi+630]
    ; ---- SIMD scale decode: 16 int8 scales ----
    movzx eax, word [rdi+208]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmovss xmm2, [r15+256]
    vmulss xmm4, xmm4, xmm2
    vbroadcastss ymm4, xmm4
    vpmovsxbd ymm2, qword [rdi+192]
    vpmovsxbd ymm3, qword [rdi+200]
    vcvtdq2ps ymm2, ymm2
    vmulps ymm2, ymm2, ymm4
    vmovups [rsp+0], ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps ymm3, ymm3, ymm4
    vmovups [rsp+32], ymm3
    vfmadd231ps ymm6, ymm2, [r15+260]
    vfmadd231ps ymm6, ymm3, [r15+292]
    ; ===== half 0 =====
    vmovdqu ymm2, [rdi]
    vmovdqu ymm3, [rdi+32]
    vmovdqu ymm4, [rdi+128]
    vmovdqu ymm15, [rel mask03]
    vpand ymm5, ymm2, ymm10
    vpand ymm12, ymm4, ymm15
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm0, 0, 1, 0, ymm12
    vmovdqu ymm15, [rel mask0C]
    vpand ymm5, ymm3, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 2
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm7, 2, 3, 32, ymm12
    vmovdqu ymm15, [rel mask30]
    vpsrlw ymm5, ymm2, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 4
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm8, 4, 5, 64, ymm12
    vmovdqu ymm15, [rel maskC0]
    vpsrlw ymm5, ymm3, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 6
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm9, 6, 7, 96, ymm12
    ; ===== half 1 =====
    vmovdqu ymm2, [rdi+64]
    vmovdqu ymm3, [rdi+96]
    vmovdqu ymm4, [rdi+160]
    vmovdqu ymm15, [rel mask03]
    vpand ymm5, ymm2, ymm10
    vpand ymm12, ymm4, ymm15
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm0, 8, 9, 128, ymm12
    vmovdqu ymm15, [rel mask0C]
    vpand ymm5, ymm3, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 2
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm7, 10, 11, 160, ymm12
    vmovdqu ymm15, [rel mask30]
    vpsrlw ymm5, ymm2, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 4
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm8, 12, 13, 192, ymm12
    vmovdqu ymm15, [rel maskC0]
    vpsrlw ymm5, ymm3, 4
    vpand ymm5, ymm5, ymm10
    vpand ymm12, ymm4, ymm15
    vpsrlw ymm12, ymm12, 6
    vpsllw ymm12, ymm12, 4
    vpor ymm5, ymm5, ymm12
    Q6K_Q8K_CONSUME ymm9, 14, 15, 224, ymm12
    add rdi, 210
    add r15, 384
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm7
    vaddps ymm8, ymm8, ymm9
    vaddps ymm0, ymm0, ymm8
    HSUM_PS
    HSUM_Y ymm6, xmm6
    vmulss xmm15, xmm15, [rel c32f]
    vsubss xmm0, xmm0, xmm15
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE_Q8K
.early:
    ret

; ============================================================================
; Multi-token integer-dot kernels (batched prefill)
;   gemv_q4k_q8k_multi(rcx=w, rdx=xq_base, r8=y_base, r9=n_in, [rsp+40]=n_out, [rsp+48]=M)
;   gemv_q6k_q8k_multi(rcx=w, rdx=xq_base, r8=y_base, r9=n_in, [rsp+40]=n_out, [rsp+48]=M)
;   xq token stride = (n_in>>8)*384 bytes ; y token stride = n_out*4 bytes ; M in 1..4
;   M == 1 tail-jumps to the single-token kernel.
; ============================================================================

; register map for token m (0..3): xq working ptr -> XQREG(m), accumulator -> ACC(m)
%define XQ0 r8
%define XQ1 r9
%define XQ2 r10
%define XQ3 r11
%define ACC0 ymm0
%define ACC1 ymm1
%define ACC2 ymm2
%define ACC3 ymm3

%macro MULTI_PROLOGUE 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 904
    vmovdqu [rsp+576], ymm6
    vmovdqu [rsp+608], ymm7
    vmovdqu [rsp+640], ymm8
    vmovdqu [rsp+672], ymm9
    vmovdqu [rsp+704], ymm10
    vmovdqu [rsp+736], ymm11
    vmovdqu [rsp+768], ymm12
    vmovdqu [rsp+800], ymm13
    vmovdqu [rsp+832], ymm14
    vmovdqu [rsp+864], ymm15
%endmacro

%macro MULTI_EPILOGUE 0
    vmovdqu ymm6,  [rsp+576]
    vmovdqu ymm7,  [rsp+608]
    vmovdqu ymm8,  [rsp+640]
    vmovdqu ymm9,  [rsp+672]
    vmovdqu ymm10, [rsp+704]
    vmovdqu ymm11, [rsp+736]
    vmovdqu ymm12, [rsp+768]
    vmovdqu ymm13, [rsp+800]
    vmovdqu ymm14, [rsp+832]
    vmovdqu ymm15, [rsp+864]
    add rsp, 904
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro

; common setup: rcx=w, rdx=xq_base, r8=y_base, r9=n_in ; stack: rsp+624 = n_out
%macro MULTI_SETUP 0
    mov rdi, rcx
    mov rax, r9
    shr rax, 8
    mov [rsp+184], rax          ; nblocks
    imul rax, rax, 384
    mov r15, rax                ; xq token stride
    mov rax, [rsp+1008]          ; n_out
    mov [rsp+176], rax
    mov r13, rax                ; row counter
    mov rcx, rax
    shl rcx, 2                  ; y token stride
    mov [rsp+168], rcx
    mov [rsp+160], rdx          ; xq base
    mov rax, r8                 ; y ptr token 0
    mov [rsp+128], rax
    add rax, rcx
    mov [rsp+136], rax
    add rax, rcx
    mov [rsp+144], rax
    add rax, rcx
    mov [rsp+152], rax
%endmacro

; horizontal sum of ACC(m) -> store to y ptr m, advance ptr by 4
%macro MULTI_STORE_ACC 3   ; m, ymm, xmm
    vextractf128 xmm4, %2, 1
    vaddps xmm4, xmm4, %3
    vpermilps xmm5, xmm4, 0x4E
    vaddps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0xB1
    vaddps xmm4, xmm4, xmm5
    mov rax, [rsp + 128 + 8*(%1)]
    vmovss [rax], xmm4
    add rax, 4
    mov [rsp + 128 + 8*(%1)], rax
%endmacro

; ================================ Q4_K multi ================================
%macro Q4K_MULTI_BODY 1
    MULTI_PROLOGUE
    MULTI_SETUP
%%row_loop:
    test r13, r13
    jz %%done
    mov r8, [rsp+160]
    vxorps ymm0, ymm0, ymm0
    %if %1 >= 2
      lea r9, [r8 + r15]
      vxorps ymm1, ymm1, ymm1
    %endif
    %if %1 >= 3
      lea r10, [r8 + r15*2]
      vxorps ymm2, ymm2, ymm2
    %endif
    %if %1 >= 4
      lea r11, [r10 + r15]
      vxorps ymm3, ymm3, ymm3
    %endif
    mov r12, [rsp+184]
%%block_loop:
    prefetcht0 [rdi+144]
    prefetcht0 [rdi+288]
    vmovdqu xmm4, [rdi+4]
    vpand   xmm5, xmm4, [c3F]
    vpand   xmm6, xmm4, [c0F]
    vpand   xmm7, xmm4, [cC0]
    vpand   xmm8, xmm4, [cF0]
    vpsrld  xmm7, xmm7, 2
    vpsrld  xmm8, xmm8, 4
    vpshufd xmm9, xmm5, 0x00
    vpshufd xmm10, xmm6, 0xAA
    vpshufd xmm11, xmm7, 0x00
    vpor    xmm10, xmm10, xmm11
    vpblendd xmm9, xmm9, xmm10, 0x2
    vpshufd xmm12, xmm5, 0x55
    vpshufd xmm10, xmm8, 0xAA
    vpshufd xmm11, xmm7, 0x55
    vpor    xmm10, xmm10, xmm11
    vpblendd xmm12, xmm12, xmm10, 0x2
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    movzx eax, word [rdi+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vpmovzxbw xmm8, xmm9
    vmovdqu [rsp+512], xmm8
    vpmovzxbd ymm6, xmm12
    vcvtdq2ps ymm6, ymm6
    vbroadcastss ymm7, xmm5
    vmulps ymm6, ymm6, ymm7
    vmovdqu [rsp+448], ymm6
    vbroadcastss ymm7, xmm4
    vmovdqu [rsp+480], ymm7
    vpbroadcastw ymm8, word [rsp+512]
    vmovdqu [rsp+192], ymm8
    vpbroadcastw ymm8, word [rsp+514]
    vmovdqu [rsp+224], ymm8
    vpbroadcastw ymm8, word [rsp+516]
    vmovdqu [rsp+256], ymm8
    vpbroadcastw ymm8, word [rsp+518]
    vmovdqu [rsp+288], ymm8
    vpbroadcastw ymm8, word [rsp+520]
    vmovdqu [rsp+320], ymm8
    vpbroadcastw ymm8, word [rsp+522]
    vmovdqu [rsp+352], ymm8
    vpbroadcastw ymm8, word [rsp+524]
    vmovdqu [rsp+384], ymm8
    vpbroadcastw ymm8, word [rsp+526]
    vmovdqu [rsp+416], ymm8
    %if %1 >= 1
      vxorps ymm4, ymm4, ymm4
    %endif
    %if %1 >= 2
      vxorps ymm5, ymm5, ymm5
    %endif
    %if %1 >= 3
      vxorps ymm6, ymm6, ymm6
    %endif
    %if %1 >= 4
      vxorps ymm7, ymm7, ymm7
    %endif
    mov eax, 0x0F0F0F0F
    vmovd xmm8, eax
    vpbroadcastd ymm11, xmm8
    vmovdqu ymm8, [rdi + 16]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    %if %1 >= 1
      vpmaddubsw ymm12, ymm9, [r8 + 0]
      vpmaddwd ymm12, ymm12, [rsp+192]
      vpaddd ymm4, ymm4, ymm12
      vpmaddubsw ymm12, ymm10, [r8 + 32]
      vpmaddwd ymm12, ymm12, [rsp+224]
      vpaddd ymm4, ymm4, ymm12
    %endif
    %if %1 >= 2
      vpmaddubsw ymm12, ymm9, [r9 + 0]
      vpmaddwd ymm12, ymm12, [rsp+192]
      vpaddd ymm5, ymm5, ymm12
      vpmaddubsw ymm12, ymm10, [r9 + 32]
      vpmaddwd ymm12, ymm12, [rsp+224]
      vpaddd ymm5, ymm5, ymm12
    %endif
    %if %1 >= 3
      vpmaddubsw ymm12, ymm9, [r10 + 0]
      vpmaddwd ymm12, ymm12, [rsp+192]
      vpaddd ymm6, ymm6, ymm12
      vpmaddubsw ymm12, ymm10, [r10 + 32]
      vpmaddwd ymm12, ymm12, [rsp+224]
      vpaddd ymm6, ymm6, ymm12
    %endif
    %if %1 >= 4
      vpmaddubsw ymm12, ymm9, [r11 + 0]
      vpmaddwd ymm12, ymm12, [rsp+192]
      vpaddd ymm7, ymm7, ymm12
      vpmaddubsw ymm12, ymm10, [r11 + 32]
      vpmaddwd ymm12, ymm12, [rsp+224]
      vpaddd ymm7, ymm7, ymm12
    %endif
    vmovdqu ymm8, [rdi + 48]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    %if %1 >= 1
      vpmaddubsw ymm12, ymm9, [r8 + 64]
      vpmaddwd ymm12, ymm12, [rsp+256]
      vpaddd ymm4, ymm4, ymm12
      vpmaddubsw ymm12, ymm10, [r8 + 96]
      vpmaddwd ymm12, ymm12, [rsp+288]
      vpaddd ymm4, ymm4, ymm12
    %endif
    %if %1 >= 2
      vpmaddubsw ymm12, ymm9, [r9 + 64]
      vpmaddwd ymm12, ymm12, [rsp+256]
      vpaddd ymm5, ymm5, ymm12
      vpmaddubsw ymm12, ymm10, [r9 + 96]
      vpmaddwd ymm12, ymm12, [rsp+288]
      vpaddd ymm5, ymm5, ymm12
    %endif
    %if %1 >= 3
      vpmaddubsw ymm12, ymm9, [r10 + 64]
      vpmaddwd ymm12, ymm12, [rsp+256]
      vpaddd ymm6, ymm6, ymm12
      vpmaddubsw ymm12, ymm10, [r10 + 96]
      vpmaddwd ymm12, ymm12, [rsp+288]
      vpaddd ymm6, ymm6, ymm12
    %endif
    %if %1 >= 4
      vpmaddubsw ymm12, ymm9, [r11 + 64]
      vpmaddwd ymm12, ymm12, [rsp+256]
      vpaddd ymm7, ymm7, ymm12
      vpmaddubsw ymm12, ymm10, [r11 + 96]
      vpmaddwd ymm12, ymm12, [rsp+288]
      vpaddd ymm7, ymm7, ymm12
    %endif
    vmovdqu ymm8, [rdi + 80]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    %if %1 >= 1
      vpmaddubsw ymm12, ymm9, [r8 + 128]
      vpmaddwd ymm12, ymm12, [rsp+320]
      vpaddd ymm4, ymm4, ymm12
      vpmaddubsw ymm12, ymm10, [r8 + 160]
      vpmaddwd ymm12, ymm12, [rsp+352]
      vpaddd ymm4, ymm4, ymm12
    %endif
    %if %1 >= 2
      vpmaddubsw ymm12, ymm9, [r9 + 128]
      vpmaddwd ymm12, ymm12, [rsp+320]
      vpaddd ymm5, ymm5, ymm12
      vpmaddubsw ymm12, ymm10, [r9 + 160]
      vpmaddwd ymm12, ymm12, [rsp+352]
      vpaddd ymm5, ymm5, ymm12
    %endif
    %if %1 >= 3
      vpmaddubsw ymm12, ymm9, [r10 + 128]
      vpmaddwd ymm12, ymm12, [rsp+320]
      vpaddd ymm6, ymm6, ymm12
      vpmaddubsw ymm12, ymm10, [r10 + 160]
      vpmaddwd ymm12, ymm12, [rsp+352]
      vpaddd ymm6, ymm6, ymm12
    %endif
    %if %1 >= 4
      vpmaddubsw ymm12, ymm9, [r11 + 128]
      vpmaddwd ymm12, ymm12, [rsp+320]
      vpaddd ymm7, ymm7, ymm12
      vpmaddubsw ymm12, ymm10, [r11 + 160]
      vpmaddwd ymm12, ymm12, [rsp+352]
      vpaddd ymm7, ymm7, ymm12
    %endif
    vmovdqu ymm8, [rdi + 112]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    %if %1 >= 1
      vpmaddubsw ymm12, ymm9, [r8 + 192]
      vpmaddwd ymm12, ymm12, [rsp+384]
      vpaddd ymm4, ymm4, ymm12
      vpmaddubsw ymm12, ymm10, [r8 + 224]
      vpmaddwd ymm12, ymm12, [rsp+416]
      vpaddd ymm4, ymm4, ymm12
    %endif
    %if %1 >= 2
      vpmaddubsw ymm12, ymm9, [r9 + 192]
      vpmaddwd ymm12, ymm12, [rsp+384]
      vpaddd ymm5, ymm5, ymm12
      vpmaddubsw ymm12, ymm10, [r9 + 224]
      vpmaddwd ymm12, ymm12, [rsp+416]
      vpaddd ymm5, ymm5, ymm12
    %endif
    %if %1 >= 3
      vpmaddubsw ymm12, ymm9, [r10 + 192]
      vpmaddwd ymm12, ymm12, [rsp+384]
      vpaddd ymm6, ymm6, ymm12
      vpmaddubsw ymm12, ymm10, [r10 + 224]
      vpmaddwd ymm12, ymm12, [rsp+416]
      vpaddd ymm6, ymm6, ymm12
    %endif
    %if %1 >= 4
      vpmaddubsw ymm12, ymm9, [r11 + 192]
      vpmaddwd ymm12, ymm12, [rsp+384]
      vpaddd ymm7, ymm7, ymm12
      vpmaddubsw ymm12, ymm10, [r11 + 224]
      vpmaddwd ymm12, ymm12, [rsp+416]
      vpaddd ymm7, ymm7, ymm12
    %endif
    %if %1 >= 1
      vbroadcastss ymm8, [r8+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm4
      vfmadd231ps ymm0, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm0, ymm11, [r8+324]
    %endif
    %if %1 >= 2
      vbroadcastss ymm8, [r9+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm5
      vfmadd231ps ymm1, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm1, ymm11, [r9+324]
    %endif
    %if %1 >= 3
      vbroadcastss ymm8, [r10+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm6
      vfmadd231ps ymm2, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm2, ymm11, [r10+324]
    %endif
    %if %1 >= 4
      vbroadcastss ymm8, [r11+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm7
      vfmadd231ps ymm3, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm3, ymm11, [r11+324]
    %endif
    add rdi, 144
    %if %1 >= 1
      add r8, 384
    %endif
    %if %1 >= 2
      add r9, 384
    %endif
    %if %1 >= 3
      add r10, 384
    %endif
    %if %1 >= 4
      add r11, 384
    %endif
    dec r12
    jnz %%block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    %if %1 >= 2
      MULTI_STORE_ACC 1, ymm1, xmm1
    %endif
    %if %1 >= 3
      MULTI_STORE_ACC 2, ymm2, xmm2
    %endif
    %if %1 >= 4
      MULTI_STORE_ACC 3, ymm3, xmm3
    %endif
    dec r13
    jnz %%row_loop
%%done:
    MULTI_EPILOGUE
%endmacro

global gemv_q4k_q8k_multi
gemv_q4k_q8k_multi:
    mov rax, [rsp+48]
    cmp rax, 1
    je gemv_q4k_q8k_f32
    cmp rax, 2
    je .m2
    cmp rax, 3
    je .m3
    jmp .m4
.m2:
    Q4K_MULTI_BODY 2
.m3:
    Q4K_MULTI_BODY 3
.m4:
    Q4K_MULTI_BODY 4

; horizontal sum of ACC(m) for Q6K layout (y ptrs at rsp+256)
%macro Q6K_STORE_ACC 3   ; m, ymm, xmm
    vextractf128 xmm4, %2, 1
    vaddps xmm4, xmm4, %3
    vpermilps xmm5, xmm4, 0x4E
    vaddps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0xB1
    vaddps xmm4, xmm4, xmm5
    mov rax, [rsp + 256 + 8*(%1)]
    vmovss [rax], xmm4
    add rax, 4
    mov [rsp + 256 + 8*(%1)], rax
%endmacro

; ================================ Q6_K multi ================================
%macro Q6K_MULTI_PROLOGUE 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 648
    vmovdqu [rsp+320], ymm6
    vmovdqu [rsp+352], ymm7
    vmovdqu [rsp+384], ymm8
    vmovdqu [rsp+416], ymm9
    vmovdqu [rsp+448], ymm10
    vmovdqu [rsp+480], ymm11
    vmovdqu [rsp+512], ymm12
    vmovdqu [rsp+544], ymm13
    vmovdqu [rsp+576], ymm14
    vmovdqu [rsp+608], ymm15
%endmacro

%macro Q6K_MULTI_EPILOGUE 0
    vmovdqu ymm6,  [rsp+320]
    vmovdqu ymm7,  [rsp+352]
    vmovdqu ymm8,  [rsp+384]
    vmovdqu ymm9,  [rsp+416]
    vmovdqu ymm10, [rsp+448]
    vmovdqu ymm11, [rsp+480]
    vmovdqu ymm12, [rsp+512]
    vmovdqu ymm13, [rsp+544]
    vmovdqu ymm14, [rsp+576]
    vmovdqu ymm15, [rsp+608]
    add rsp, 648
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro

; one 32-weight group: q bytes are in ymm4; consume for M tokens
; args: h, qg, M
%macro Q6K_MULTI_CONSUME 3
    %assign m 0
    %rep %3
      %if m == 0
        vpmaddubsw ymm10, ymm4, [r8 + (%1)*128 + (%2)*32]
      %elif m == 1
        vpmaddubsw ymm10, ymm4, [r9 + (%1)*128 + (%2)*32]
      %elif m == 2
        vpmaddubsw ymm10, ymm4, [r10 + (%1)*128 + (%2)*32]
      %else
        vpmaddubsw ymm10, ymm4, [r11 + (%1)*128 + (%2)*32]
      %endif
      vpmaddwd ymm10, ymm10, ymm14
      vcvtdq2ps ymm10, ymm10
      vbroadcastss xmm11, [rsp + 64*m + 4*((%1)*8 + 2*(%2))]
      vbroadcastss xmm12, [rsp + 64*m + 4*((%1)*8 + 2*(%2) + 1)]
      vinsertf128 ymm11, ymm11, xmm12, 1
      %if m == 0
        vfmadd231ps ymm0, ymm10, ymm11
      %elif m == 1
        vfmadd231ps ymm1, ymm10, ymm11
      %elif m == 2
        vfmadd231ps ymm2, ymm10, ymm11
      %else
        vfmadd231ps ymm3, ymm10, ymm11
      %endif
      %assign m m+1
    %endrep
%endmacro

%macro Q6K_MULTI_BODY 1
    Q6K_MULTI_PROLOGUE
    mov rdi, rcx
    mov rax, r9
    shr rax, 8
    mov [rsp+312], rax
    imul rax, rax, 384
    mov r15, rax
    mov rax, [rsp+752]            ; n_out (old rsp+40)
    mov [rsp+304], rax
    mov r13, rax
    mov rcx, rax
    shl rcx, 2
    mov [rsp+296], rcx
    mov [rsp+288], rdx
    mov rax, r8
    mov [rsp+256], rax
    add rax, rcx
    mov [rsp+264], rax
    add rax, rcx
    mov [rsp+272], rax
    add rax, rcx
    mov [rsp+280], rax
    mov eax, 0x0F0F0F0F
    vmovd xmm13, eax
    vpbroadcastd ymm13, xmm13
    mov eax, 0x00010001
    vmovd xmm14, eax
    vpbroadcastd ymm14, xmm14
    mov eax, 0x42000000           ; 32.0f
    vmovd xmm15, eax
    vpbroadcastd ymm15, xmm15
%%row_loop:
    test r13, r13
    jz %%done
    mov r8, [rsp+288]
    vxorps ymm0, ymm0, ymm0
    %if %1 >= 2
      lea r9, [r8 + r15]
      vxorps ymm1, ymm1, ymm1
    %endif
    %if %1 >= 3
      lea r10, [r8 + r15*2]
      vxorps ymm2, ymm2, ymm2
    %endif
    %if %1 >= 4
      lea r11, [r10 + r15]
      vxorps ymm3, ymm3, ymm3
    %endif
    mov r12, [rsp+312]
%%block_loop:
    prefetcht0 [rdi+210]
    ; ---- shared SIMD scale decode ----
    movzx eax, word [rdi+208]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
    vpmovsxbd ymm6, qword [rdi+192]
    vpmovsxbd ymm7, qword [rdi+200]
    vcvtdq2ps ymm6, ymm6
    vmulps ymm6, ymm6, ymm4
    vcvtdq2ps ymm7, ymm7
    vmulps ymm7, ymm7, ymm4
    ; ---- per-token scales and min-term accumulation ----
    %assign m 0
    %rep %1
      %if m == 0
        vmovss xmm4, [r8+256]
        vbroadcastss ymm4, xmm4
        vmulps ymm5, ymm6, ymm4
        vmovups [rsp + 64*m], ymm5
        vmulps ymm8, ymm7, ymm4
        vmovups [rsp + 64*m + 32], ymm8
        vmulps ymm5, ymm5, [r8+260]
        vfmadd231ps ymm5, ymm8, [r8+292]
        vfnmadd231ps ymm0, ymm5, ymm15
      %elif m == 1
        vmovss xmm4, [r9+256]
        vbroadcastss ymm4, xmm4
        vmulps ymm5, ymm6, ymm4
        vmovups [rsp + 64*m], ymm5
        vmulps ymm8, ymm7, ymm4
        vmovups [rsp + 64*m + 32], ymm8
        vmulps ymm5, ymm5, [r9+260]
        vfmadd231ps ymm5, ymm8, [r9+292]
        vfnmadd231ps ymm1, ymm5, ymm15
      %elif m == 2
        vmovss xmm4, [r10+256]
        vbroadcastss ymm4, xmm4
        vmulps ymm5, ymm6, ymm4
        vmovups [rsp + 64*m], ymm5
        vmulps ymm8, ymm7, ymm4
        vmovups [rsp + 64*m + 32], ymm8
        vmulps ymm5, ymm5, [r10+260]
        vfmadd231ps ymm5, ymm8, [r10+292]
        vfnmadd231ps ymm2, ymm5, ymm15
      %else
        vmovss xmm4, [r11+256]
        vbroadcastss ymm4, xmm4
        vmulps ymm5, ymm6, ymm4
        vmovups [rsp + 64*m], ymm5
        vmulps ymm8, ymm7, ymm4
        vmovups [rsp + 64*m + 32], ymm8
        vmulps ymm5, ymm5, [r11+260]
        vfmadd231ps ymm5, ymm8, [r11+292]
        vfnmadd231ps ymm3, ymm5, ymm15
      %endif
      %assign m m+1
    %endrep
    ; ---- half 0 ----
    vmovdqu ymm5, [rdi]
    vmovdqu ymm6, [rdi+32]
    vmovdqu ymm7, [rdi+128]
    ; q1
    vpand ymm4, ymm5, ymm13
    vmovdqu ymm8, [rel mask03]
    vpand ymm9, ymm7, ymm8
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 0, 0, %1
    ; q2
    vpand ymm4, ymm6, ymm13
    vmovdqu ymm8, [rel mask0C]
    vpand ymm9, ymm7, ymm8
    vpsrlw ymm9, ymm9, 2
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 0, 1, %1
    ; q3
    vpsrlw ymm4, ymm5, 4
    vpand ymm4, ymm4, ymm13
    vmovdqu ymm8, [rel mask30]
    vpand ymm9, ymm7, ymm8
    vpor ymm4, ymm4, ymm9
        Q6K_MULTI_CONSUME 0, 2, %1
    ; q4
    vpsrlw ymm4, ymm6, 4
    vpand ymm4, ymm4, ymm13
    vmovdqu ymm8, [rel maskC0]
    vpand ymm9, ymm7, ymm8
    vpsrlw ymm9, ymm9, 6
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 0, 3, %1
    ; ---- half 1 ----
    vmovdqu ymm5, [rdi+64]
    vmovdqu ymm6, [rdi+96]
    vmovdqu ymm7, [rdi+160]
    ; q1
    vpand ymm4, ymm5, ymm13
    vmovdqu ymm8, [rel mask03]
    vpand ymm9, ymm7, ymm8
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 1, 0, %1
    ; q2
    vpand ymm4, ymm6, ymm13
    vmovdqu ymm8, [rel mask0C]
    vpand ymm9, ymm7, ymm8
    vpsrlw ymm9, ymm9, 2
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 1, 1, %1
    ; q3
    vpsrlw ymm4, ymm5, 4
    vpand ymm4, ymm4, ymm13
    vmovdqu ymm8, [rel mask30]
    vpand ymm9, ymm7, ymm8
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 1, 2, %1
    ; q4
    vpsrlw ymm4, ymm6, 4
    vpand ymm4, ymm4, ymm13
    vmovdqu ymm8, [rel maskC0]
    vpand ymm9, ymm7, ymm8
    vpsrlw ymm9, ymm9, 6
    vpsllw ymm9, ymm9, 4
    vpor ymm4, ymm4, ymm9
    Q6K_MULTI_CONSUME 1, 3, %1
    add rdi, 210
    %if %1 >= 1
      add r8, 384
    %endif
    %if %1 >= 2
      add r9, 384
    %endif
    %if %1 >= 3
      add r10, 384
    %endif
    %if %1 >= 4
      add r11, 384
    %endif
    dec r12
    jnz %%block_loop
    Q6K_STORE_ACC 0, ymm0, xmm0
    %if %1 >= 2
      Q6K_STORE_ACC 1, ymm1, xmm1
    %endif
    %if %1 >= 3
      Q6K_STORE_ACC 2, ymm2, xmm2
    %endif
    %if %1 >= 4
      Q6K_STORE_ACC 3, ymm3, xmm3
    %endif
    dec r13
    jnz %%row_loop
%%done:
    Q6K_MULTI_EPILOGUE
%endmacro

global gemv_q6k_q8k_multi
gemv_q6k_q8k_multi:
    mov rax, [rsp+48]
    cmp rax, 1
    je gemv_q6k_q8k_f32
    cmp rax, 2
    je .m2
    cmp rax, 3
    je .m3
    jmp .m4
.m2:
    Q6K_MULTI_BODY 2
.m3:
    Q6K_MULTI_BODY 3
.m4:
    Q6K_MULTI_BODY 4


; ================================ Q5_K multi ================================
%macro Q5K_DOT 5   ; m, xreg, acc, qoff, scoff
    vpmaddubsw ymm4, ymm5, [%2 + %4]
    vpmaddwd ymm4, ymm4, ymm14
    vcvtdq2ps ymm4, ymm4
    vbroadcastss ymm7, [rsp + 32*%1 + %5]
    vfmadd231ps %3, ymm4, ymm7
%endmacro

%macro Q5K_MULTI_BODY 1
    MULTI_PROLOGUE
    MULTI_SETUP
%%row_loop:
    test r13, r13
    jz %%done
    mov r8, [rsp+160]
    vxorps ymm0, ymm0, ymm0
    %if %1 >= 2
      lea r9, [r8 + r15]
      vxorps ymm1, ymm1, ymm1
    %endif
    %if %1 >= 3
      lea r10, [r8 + r15*2]
      vxorps ymm2, ymm2, ymm2
    %endif
    %if %1 >= 4
      lea r11, [r10 + r15]
      vxorps ymm3, ymm3, ymm3
    %endif
    mov r12, [rsp+184]
%%block_loop:
    prefetcht0 [rdi+176]
    prefetcht0 [rdi+352]
    vmovdqu xmm4, [rdi+4]
    vpand xmm5, xmm4, [q5_mask_loA]
    vpshufb xmm8, xmm4, [q5_shuf_C_hi]
    vpand xmm8, xmm8, [c0F]
    vpshufb xmm10, xmm4, [q5_shuf_A_hi]
    vpand xmm10, xmm10, [cC0]
    vpsrlw xmm10, xmm10, 2
    vpor xmm8, xmm8, xmm10
    vpor xmm5, xmm5, xmm8
    vpshufb xmm12, xmm4, [q5_shuf_B_lo]
    vpand xmm12, xmm12, [c3F]
    vpshufb xmm8, xmm4, [q5_shuf_C_hi]
    vpand xmm8, xmm8, [cF0]
    vpsrlw xmm8, xmm8, 4
    vpshufb xmm10, xmm4, [q5_shuf_B_hi]
    vpand xmm10, xmm10, [cC0]
    vpsrlw xmm10, xmm10, 2
    vpor xmm8, xmm8, xmm10
    vpor xmm12, xmm12, xmm8
    vpmovzxbw xmm8, xmm5
    vmovdqu [rsp+512], xmm8
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    movzx eax, word [rdi+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vpmovzxbd ymm6, xmm12
    vcvtdq2ps ymm6, ymm6
    vbroadcastss ymm7, xmm5
    vmulps ymm6, ymm6, ymm7
    vmovdqu [rsp+448], ymm6
    vbroadcastss ymm7, xmm4
    vmovdqu [rsp+480], ymm7
    vpbroadcastw ymm8, word [rsp+512]
    vmovdqu [rsp+192], ymm8
    vpbroadcastw ymm8, word [rsp+514]
    vmovdqu [rsp+224], ymm8
    vpbroadcastw ymm8, word [rsp+516]
    vmovdqu [rsp+256], ymm8
    vpbroadcastw ymm8, word [rsp+518]
    vmovdqu [rsp+288], ymm8
    vpbroadcastw ymm8, word [rsp+520]
    vmovdqu [rsp+320], ymm8
    vpbroadcastw ymm8, word [rsp+522]
    vmovdqu [rsp+352], ymm8
    vpbroadcastw ymm8, word [rsp+524]
    vmovdqu [rsp+384], ymm8
    vpbroadcastw ymm8, word [rsp+526]
    vmovdqu [rsp+416], ymm8
    %if %1 >= 1
      vxorps ymm4, ymm4, ymm4
    %endif
    %if %1 >= 2
      vxorps ymm5, ymm5, ymm5
    %endif
    %if %1 >= 3
      vxorps ymm6, ymm6, ymm6
    %endif
    %if %1 >= 4
      vxorps ymm7, ymm7, ymm7
    %endif
    mov eax, 0x0F0F0F0F
    vmovd xmm8, eax
    vpbroadcastd ymm15, xmm8
    mov eax, 0x10101010
    vmovd xmm8, eax
    vpbroadcastd ymm14, xmm8
    vmovdqu ymm13, [rdi+16]
    vmovdqu ymm12, [rdi + 48]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 0]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 0]
      vpmaddwd ymm10, ymm10, [rsp+192]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 0]
      vpmaddwd ymm10, ymm10, [rsp+192]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 0]
      vpmaddwd ymm10, ymm10, [rsp+192]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 0]
      vpmaddwd ymm10, ymm10, [rsp+192]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 1]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 32]
      vpmaddwd ymm10, ymm10, [rsp+224]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 32]
      vpmaddwd ymm10, ymm10, [rsp+224]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 32]
      vpmaddwd ymm10, ymm10, [rsp+224]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 32]
      vpmaddwd ymm10, ymm10, [rsp+224]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vmovdqu ymm12, [rdi + 80]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 2]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 64]
      vpmaddwd ymm10, ymm10, [rsp+256]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 64]
      vpmaddwd ymm10, ymm10, [rsp+256]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 64]
      vpmaddwd ymm10, ymm10, [rsp+256]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 64]
      vpmaddwd ymm10, ymm10, [rsp+256]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 3]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 96]
      vpmaddwd ymm10, ymm10, [rsp+288]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 96]
      vpmaddwd ymm10, ymm10, [rsp+288]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 96]
      vpmaddwd ymm10, ymm10, [rsp+288]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 96]
      vpmaddwd ymm10, ymm10, [rsp+288]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vmovdqu ymm12, [rdi + 112]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 4]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 128]
      vpmaddwd ymm10, ymm10, [rsp+320]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 128]
      vpmaddwd ymm10, ymm10, [rsp+320]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 128]
      vpmaddwd ymm10, ymm10, [rsp+320]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 128]
      vpmaddwd ymm10, ymm10, [rsp+320]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 5]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 160]
      vpmaddwd ymm10, ymm10, [rsp+352]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 160]
      vpmaddwd ymm10, ymm10, [rsp+352]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 160]
      vpmaddwd ymm10, ymm10, [rsp+352]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 160]
      vpmaddwd ymm10, ymm10, [rsp+352]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vmovdqu ymm12, [rdi + 144]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 6]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 192]
      vpmaddwd ymm10, ymm10, [rsp+384]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 192]
      vpmaddwd ymm10, ymm10, [rsp+384]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 192]
      vpmaddwd ymm10, ymm10, [rsp+384]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 192]
      vpmaddwd ymm10, ymm10, [rsp+384]
      vpaddd ymm7, ymm7, ymm10
    %endif
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 7]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    %if %1 >= 1
      vpmaddubsw ymm10, ymm8, [r8 + 224]
      vpmaddwd ymm10, ymm10, [rsp+416]
      vpaddd ymm4, ymm4, ymm10
    %endif
    %if %1 >= 2
      vpmaddubsw ymm10, ymm8, [r9 + 224]
      vpmaddwd ymm10, ymm10, [rsp+416]
      vpaddd ymm5, ymm5, ymm10
    %endif
    %if %1 >= 3
      vpmaddubsw ymm10, ymm8, [r10 + 224]
      vpmaddwd ymm10, ymm10, [rsp+416]
      vpaddd ymm6, ymm6, ymm10
    %endif
    %if %1 >= 4
      vpmaddubsw ymm10, ymm8, [r11 + 224]
      vpmaddwd ymm10, ymm10, [rsp+416]
      vpaddd ymm7, ymm7, ymm10
    %endif
    %if %1 >= 1
      vbroadcastss ymm8, [r8+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm4
      vfmadd231ps ymm0, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm0, ymm11, [r8+324]
    %endif
    %if %1 >= 2
      vbroadcastss ymm8, [r9+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm5
      vfmadd231ps ymm1, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm1, ymm11, [r9+324]
    %endif
    %if %1 >= 3
      vbroadcastss ymm8, [r10+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm6
      vfmadd231ps ymm2, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm2, ymm11, [r10+324]
    %endif
    %if %1 >= 4
      vbroadcastss ymm8, [r11+256]
      vmulps ymm9, ymm8, [rsp+480]
      vcvtdq2ps ymm10, ymm7
      vfmadd231ps ymm3, ymm10, ymm9
      vmulps ymm11, ymm8, [rsp+448]
      vfnmadd231ps ymm3, ymm11, [r11+324]
    %endif
    add rdi, 176
    %if %1 >= 1
      add r8, 384
    %endif
    %if %1 >= 2
      add r9, 384
    %endif
    %if %1 >= 3
      add r10, 384
    %endif
    %if %1 >= 4
      add r11, 384
    %endif
    dec r12
    jnz %%block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    %if %1 >= 2
      MULTI_STORE_ACC 1, ymm1, xmm1
    %endif
    %if %1 >= 3
      MULTI_STORE_ACC 2, ymm2, xmm2
    %endif
    %if %1 >= 4
      MULTI_STORE_ACC 3, ymm3, xmm3
    %endif
    dec r13
    jnz %%row_loop
%%done:
    MULTI_EPILOGUE
%endmacro

global gemv_q5k_q8k_multi
gemv_q5k_q8k_multi:
    mov rax, [rsp+48]
    cmp rax, 1
    je .m1
    cmp rax, 2
    je .m2
    cmp rax, 3
    je .m3
    jmp .m4
.m1:
    Q5K_MULTI_BODY 1
.m2:
    Q5K_MULTI_BODY 2
.m3:
    Q5K_MULTI_BODY 3
.m4:
    Q5K_MULTI_BODY 4

; ============================================================================

; ================================ 8-token multi (M == 8) ================================
%macro M8_PROLOGUE 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 704
    vmovdqu [rsp+384], ymm8
    vmovdqu [rsp+416], ymm9
    vmovdqu [rsp+448], ymm10
    vmovdqu [rsp+480], ymm11
    vmovdqu [rsp+512], ymm12
    vmovdqu [rsp+544], ymm13
    vmovdqu [rsp+576], ymm14
    vmovdqu [rsp+608], ymm15
%endmacro
%macro M8_EPILOGUE 0
    vmovdqu ymm8,  [rsp+384]
    vmovdqu ymm9,  [rsp+416]
    vmovdqu ymm10, [rsp+448]
    vmovdqu ymm11, [rsp+480]
    vmovdqu ymm12, [rsp+512]
    vmovdqu ymm13, [rsp+544]
    vmovdqu ymm14, [rsp+576]
    vmovdqu ymm15, [rsp+608]
    add rsp, 704
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro
%macro M8_STORE_ACC 3
    vextractf128 xmm8, %2, 1
    vaddps xmm8, xmm8, %3
    vpermilps xmm9, xmm8, 0x4E
    vaddps xmm8, xmm8, xmm9
    vpermilps xmm9, xmm8, 0xB1
    vaddps xmm8, xmm8, xmm9
    mov rax, [rsp + 256 + 8*(%1)]
    vmovss [rax], xmm8
    add rax, 4
    mov [rsp + 256 + 8*(%1)], rax
%endmacro
%macro M8_SETUP 0
    mov rdi, rcx
    mov [rsp+320], rdx
    mov rax, r9
    shr rax, 8
    mov [rsp+336], rax
    imul rax, rax, 384
    mov r15, rax
    mov rax, [rsp+808]
    mov r13, rax
    mov rcx, rax
    shl rcx, 2
    mov [rsp+328], rcx
    mov rax, r8
    mov [rsp+256], rax
    add rax, rcx
    mov [rsp+264], rax
    add rax, rcx
    mov [rsp+272], rax
    add rax, rcx
    mov [rsp+280], rax
    add rax, rcx
    mov [rsp+288], rax
    add rax, rcx
    mov [rsp+296], rax
    add rax, rcx
    mov [rsp+304], rax
    add rax, rcx
    mov [rsp+312], rax
%endmacro
global gemv_q4k_q8k_multi8
gemv_q4k_q8k_multi8:
    M8_PROLOGUE
    M8_SETUP
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+320]
    lea r9, [r8+r15]
    lea r10, [r8+r15*2]
    lea r11, [r10+r15]
    lea rbx, [r8+r15*4]
    lea rbp, [rbx+r15]
    lea rsi, [rbp+r15]
    lea r14, [rsi+r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    mov r12, [rsp+336]
.block_loop:

    prefetcht0 [rdi+144]
    prefetcht0 [rdi+288]
    vmovdqu xmm8, [rdi+4]
    vpand xmm9, xmm8, [c3F]
    vpand xmm10, xmm8, [c0F]
    vpand xmm11, xmm8, [cC0]
    vpand xmm12, xmm8, [cF0]
    vpsrld xmm11, xmm11, 2
    vpsrld xmm12, xmm12, 4
    vpshufd xmm13, xmm9, 0x00
    vpshufd xmm14, xmm10, 0xAA
    vpshufd xmm15, xmm11, 0x00
    vpor xmm14, xmm14, xmm15
    vpblendd xmm13, xmm13, xmm14, 0x2
    vpshufd xmm14, xmm9, 0x55
    vpshufd xmm15, xmm12, 0xAA
    vpshufd xmm8, xmm11, 0x55
    vpor xmm15, xmm15, xmm8
    vpblendd xmm14, xmm14, xmm15, 0x2
    vpmovzxbd ymm13, xmm13
    vcvtdq2ps ymm13, ymm13
    vpmovzxbd ymm14, xmm14
    vcvtdq2ps ymm14, ymm14
    movzx eax, word [rdi]
    vmovd xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vmulps ymm13, ymm13, ymm8
    movzx eax, word [rdi+2]
    vmovd xmm9, eax
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    vmulps ymm14, ymm14, ymm9
    vmovss xmm10, [r8+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+0], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm0, ymm11, [r8+324]
    vmovss xmm10, [r9+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+32], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm1, ymm11, [r9+324]
    vmovss xmm10, [r10+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+64], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm2, ymm11, [r10+324]
    vmovss xmm10, [r11+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+96], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm3, ymm11, [r11+324]
    vmovss xmm10, [rbx+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+128], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm4, ymm11, [rbx+324]
    vmovss xmm10, [rbp+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+160], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm5, ymm11, [rbp+324]
    vmovss xmm10, [rsi+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+192], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm6, ymm11, [rsi+324]
    vmovss xmm10, [r14+256]
    vbroadcastss ymm10, xmm10
    vmulps ymm11, ymm13, ymm10
    vmovups [rsp+224], ymm11
    vmulps ymm11, ymm14, ymm10
    vfnmadd231ps ymm7, ymm11, [r14+324]
    mov eax, 0x00010001
    vmovd xmm9, eax
    vpbroadcastd ymm9, xmm9
    mov eax, 0x0F0F0F0F
    vmovd xmm10, eax
    vpbroadcastd ymm10, xmm10
    %assign g 0
    %rep 4
      %assign qoff (2*g)*32
      %assign soff 8*g
      vmovdqu ymm12, [rdi + 16 + g*32]
      vpand ymm11, ymm12, ymm10
      vpmaddubsw ymm14, ymm11, [r8 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 0 + soff]
      vfmadd231ps ymm0, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r9 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 32 + soff]
      vfmadd231ps ymm1, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r10 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 64 + soff]
      vfmadd231ps ymm2, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r11 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 96 + soff]
      vfmadd231ps ymm3, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbx + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 128 + soff]
      vfmadd231ps ymm4, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbp + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 160 + soff]
      vfmadd231ps ymm5, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rsi + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 192 + soff]
      vfmadd231ps ymm6, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r14 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 224 + soff]
      vfmadd231ps ymm7, ymm14, ymm8
      vpsrlw ymm11, ymm12, 4
      vpand ymm11, ymm11, ymm10
      vpmaddubsw ymm14, ymm11, [r8 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 0 + soff + 4]
      vfmadd231ps ymm0, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r9 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 32 + soff + 4]
      vfmadd231ps ymm1, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r10 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 64 + soff + 4]
      vfmadd231ps ymm2, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r11 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 96 + soff + 4]
      vfmadd231ps ymm3, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbx + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 128 + soff + 4]
      vfmadd231ps ymm4, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbp + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 160 + soff + 4]
      vfmadd231ps ymm5, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rsi + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 192 + soff + 4]
      vfmadd231ps ymm6, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r14 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 224 + soff + 4]
      vfmadd231ps ymm7, ymm14, ymm8
      %assign g g+1
    %endrep
    add rdi, 144
    add r8, 384
    add r9, 384
    add r10, 384
    add r11, 384
    add rbx, 384
    add rbp, 384
    add rsi, 384
    add r14, 384
    dec r12
    jnz .block_loop
    M8_STORE_ACC 0, ymm0, xmm0
    M8_STORE_ACC 1, ymm1, xmm1
    M8_STORE_ACC 2, ymm2, xmm2
    M8_STORE_ACC 3, ymm3, xmm3
    M8_STORE_ACC 4, ymm4, xmm4
    M8_STORE_ACC 5, ymm5, xmm5
    M8_STORE_ACC 6, ymm6, xmm6
    M8_STORE_ACC 7, ymm7, xmm7
    dec r13
    jnz .row_loop
.done:
    M8_EPILOGUE

global gemv_q5k_q8k_multi8
gemv_q5k_q8k_multi8:
    M8_PROLOGUE
    M8_SETUP
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+320]
    lea r9, [r8+r15]
    lea r10, [r8+r15*2]
    lea r11, [r10+r15]
    lea rbx, [r8+r15*4]
    lea rbp, [rbx+r15]
    lea rsi, [rbp+r15]
    lea r14, [rsi+r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    mov r12, [rsp+336]
.block_loop:

    prefetcht0 [rdi+176]
    prefetcht0 [rdi+352]
    vmovdqu xmm8, [rdi+4]
    vpand xmm9, xmm8, [q5_mask_loA]
    vpshufb xmm11, xmm8, [q5_shuf_C_hi]
    vpand xmm11, xmm11, [c0F]
    vpshufb xmm12, xmm8, [q5_shuf_A_hi]
    vpand xmm12, xmm12, [cC0]
    vpsrlw xmm12, xmm12, 2
    vpor xmm11, xmm11, xmm12
    vpor xmm9, xmm9, xmm11
    vpshufb xmm10, xmm8, [q5_shuf_B_lo]
    vpand xmm10, xmm10, [c3F]
    vpshufb xmm11, xmm8, [q5_shuf_C_hi]
    vpand xmm11, xmm11, [cF0]
    vpsrlw xmm11, xmm11, 4
    vpshufb xmm12, xmm8, [q5_shuf_B_hi]
    vpand xmm12, xmm12, [cC0]
    vpsrlw xmm12, xmm12, 2
    vpor xmm11, xmm11, xmm12
    vpor xmm10, xmm10, xmm11
    vpmovzxbd ymm9, xmm9
    vcvtdq2ps ymm9, ymm9
    vpmovzxbd ymm10, xmm10
    vcvtdq2ps ymm10, ymm10
    movzx eax, word [rdi]
    vmovd xmm11, eax
    vcvtph2ps xmm11, xmm11
    vbroadcastss ymm11, xmm11
    vmulps ymm9, ymm9, ymm11
    movzx eax, word [rdi+2]
    vmovd xmm12, eax
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vmulps ymm10, ymm10, ymm12
    vmovss xmm11, [r8+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+0], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm0, ymm12, [r8+324]
    vmovss xmm11, [r9+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+32], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm1, ymm12, [r9+324]
    vmovss xmm11, [r10+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+64], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm2, ymm12, [r10+324]
    vmovss xmm11, [r11+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+96], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm3, ymm12, [r11+324]
    vmovss xmm11, [rbx+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+128], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm4, ymm12, [rbx+324]
    vmovss xmm11, [rbp+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+160], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm5, ymm12, [rbp+324]
    vmovss xmm11, [rsi+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+192], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm6, ymm12, [rsi+324]
    vmovss xmm11, [r14+256]
    vbroadcastss ymm11, xmm11
    vmulps ymm12, ymm9, ymm11
    vmovups [rsp+224], ymm12
    vmulps ymm12, ymm10, ymm11
    vfnmadd231ps ymm7, ymm12, [r14+324]
    mov eax, 0x00010001
    vmovd xmm9, eax
    vpbroadcastd ymm9, xmm9
    mov eax, 0x10101010
    vmovd xmm10, eax
    vpbroadcastd ymm10, xmm10
    vmovdqu ymm15, [rdi+16]
    %assign g 0
    %rep 4
      %assign qoff (2*g)*32
      %assign soff 8*g
      vmovdqu ymm12, [rdi + 48 + g*32]
      vpand ymm11, ymm12, [c0F]
      vpbroadcastb ymm8, [q5_bits + 2*g]
      vpand ymm13, ymm15, ymm8
      vpcmpeqb ymm13, ymm13, ymm8
      vpand ymm13, ymm13, ymm10
      vpor ymm11, ymm11, ymm13
      vpmaddubsw ymm14, ymm11, [r8 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 0 + soff]
      vfmadd231ps ymm0, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r9 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 32 + soff]
      vfmadd231ps ymm1, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r10 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 64 + soff]
      vfmadd231ps ymm2, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r11 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 96 + soff]
      vfmadd231ps ymm3, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbx + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 128 + soff]
      vfmadd231ps ymm4, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbp + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 160 + soff]
      vfmadd231ps ymm5, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rsi + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 192 + soff]
      vfmadd231ps ymm6, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r14 + qoff]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 224 + soff]
      vfmadd231ps ymm7, ymm14, ymm8
      vpsrlw ymm11, ymm12, 4
      vpand ymm11, ymm11, [c0F]
      vpbroadcastb ymm8, [q5_bits + 2*g + 1]
      vpand ymm13, ymm15, ymm8
      vpcmpeqb ymm13, ymm13, ymm8
      vpand ymm13, ymm13, ymm10
      vpor ymm11, ymm11, ymm13
      vpmaddubsw ymm14, ymm11, [r8 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 0 + soff + 4]
      vfmadd231ps ymm0, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r9 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 32 + soff + 4]
      vfmadd231ps ymm1, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r10 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 64 + soff + 4]
      vfmadd231ps ymm2, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r11 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 96 + soff + 4]
      vfmadd231ps ymm3, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbx + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 128 + soff + 4]
      vfmadd231ps ymm4, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rbp + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 160 + soff + 4]
      vfmadd231ps ymm5, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [rsi + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 192 + soff + 4]
      vfmadd231ps ymm6, ymm14, ymm8
      vpmaddubsw ymm14, ymm11, [r14 + qoff + 32]
      vpmaddwd ymm14, ymm14, ymm9
      vcvtdq2ps ymm14, ymm14
      vbroadcastss ymm8, [rsp + 224 + soff + 4]
      vfmadd231ps ymm7, ymm14, ymm8
      %assign g g+1
    %endrep
    add rdi, 176
    add r8, 384
    add r9, 384
    add r10, 384
    add r11, 384
    add rbx, 384
    add rbp, 384
    add rsi, 384
    add r14, 384
    dec r12
    jnz .block_loop
    M8_STORE_ACC 0, ymm0, xmm0
    M8_STORE_ACC 1, ymm1, xmm1
    M8_STORE_ACC 2, ymm2, xmm2
    M8_STORE_ACC 3, ymm3, xmm3
    M8_STORE_ACC 4, ymm4, xmm4
    M8_STORE_ACC 5, ymm5, xmm5
    M8_STORE_ACC 6, ymm6, xmm6
    M8_STORE_ACC 7, ymm7, xmm7
    dec r13
    jnz .row_loop
.done:
    M8_EPILOGUE


; ================================ Fused multi-group (row-major) ================================
%macro FUSED_PROLOGUE 0
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 936
    vmovdqu [rsp+608], ymm6
    vmovdqu [rsp+640], ymm7
    vmovdqu [rsp+672], ymm8
    vmovdqu [rsp+704], ymm9
    vmovdqu [rsp+736], ymm10
    vmovdqu [rsp+768], ymm11
    vmovdqu [rsp+800], ymm12
    vmovdqu [rsp+832], ymm13
    vmovdqu [rsp+864], ymm14
    vmovdqu [rsp+896], ymm15
%endmacro

%macro FUSED_EPILOGUE 0
    vmovdqu ymm6,  [rsp+608]
    vmovdqu ymm7,  [rsp+640]
    vmovdqu ymm8,  [rsp+672]
    vmovdqu ymm9,  [rsp+704]
    vmovdqu ymm10, [rsp+736]
    vmovdqu ymm11, [rsp+768]
    vmovdqu ymm12, [rsp+800]
    vmovdqu ymm13, [rsp+832]
    vmovdqu ymm14, [rsp+864]
    vmovdqu ymm15, [rsp+896]
    add rsp, 936
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    vzeroupper
    ret
%endmacro

%macro FUSED_STORE 3
    vextractf128 xmm4, %2, 1
    vaddps xmm4, xmm4, %3
    vpermilps xmm5, xmm4, 0x4E
    vaddps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0xB1
    vaddps xmm4, xmm4, xmm5
    mov rax, [rsp+144]
    mov rdx, rbp
    %if %1 == 1
      add rdx, rax
    %elif %1 == 2
      lea rdx, [rbp + rax*2]
    %elif %1 == 3
      lea rdx, [rbp + rax*2]
      add rdx, rax
    %endif
    vmovss [rdx], xmm4
%endmacro

%macro FUSED_COMMON_SETUP 0
    mov rdi, rcx
    mov [rsp+128], rdx
    mov [rsp+136], r8
    mov rax, r9
    shr rax, 8
    mov [rsp+168], rax
    imul rax, rax, 384
    mov r15, rax
    mov rax, [rsp+1040]
    mov r13, rax
    mov rcx, rax
    shl rcx, 2
    mov [rsp+144], rcx
    mov rax, [rsp+1048]
    mov rdx, rax
    and edx, 3
    jnz %%part
    mov qword [rsp+152], 4
    jmp %%ng
%%part:
    mov [rsp+152], rdx
%%ng:
    add rax, 3
    shr rax, 2
    mov [rsp+160], rax
%endmacro

%macro FUSED_Q4K_BODY 0
    FUSED_PROLOGUE
    FUSED_COMMON_SETUP
%%row_loop:
    test r13, r13
    jz %%done
    mov r14, rdi
    mov rbx, [rsp+128]
    mov rbp, [rsp+136]
    mov rsi, [rsp+160]
%%group_loop:
    mov rdi, r14
    mov r8, rbx
    lea r9, [r8+r15]
    lea r10, [r8+r15*2]
    lea r11, [r10+r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    mov r12, [rsp+168]
%%block_loop:
    prefetcht0 [rdi+144]
    prefetcht0 [rdi+288]
    ; ---- Q4_K: decode sc/mv integers once, prebuild 16-bit broadcast scale vectors ----
    vmovdqu xmm4, [rdi+4]
    vpand   xmm5, xmm4, [c3F]
    vpand   xmm6, xmm4, [c0F]
    vpand   xmm7, xmm4, [cC0]
    vpand   xmm8, xmm4, [cF0]
    vpsrld  xmm7, xmm7, 2
    vpsrld  xmm8, xmm8, 4
    vpshufd xmm9, xmm5, 0x00
    vpshufd xmm10, xmm6, 0xAA
    vpshufd xmm11, xmm7, 0x00
    vpor    xmm10, xmm10, xmm11
    vpblendd xmm9, xmm9, xmm10, 0x2
    vpshufd xmm12, xmm5, 0x55
    vpshufd xmm10, xmm8, 0xAA
    vpshufd xmm11, xmm7, 0x55
    vpor    xmm10, xmm10, xmm11
    vpblendd xmm12, xmm12, xmm10, 0x2
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    movzx eax, word [rdi+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    ; mc_base = dmin * mv[8] float vector -> [rsp+432]
    vpmovzxbd ymm6, xmm12
    vcvtdq2ps ymm6, ymm6
    vbroadcastss ymm7, xmm5
    vmulps ymm6, ymm6, ymm7
    vmovdqu [rsp+432], ymm6
    ; dw broadcast vector -> [rsp+464]
    vbroadcastss ymm7, xmm4
    vmovdqu [rsp+464], ymm7
    ; sc int16[8] -> 8 broadcast 16-bit scale vectors at [rsp+176]
    vpmovzxbw xmm8, xmm9
    vmovdqu [rsp+496], xmm8
    vpbroadcastw ymm8, word [rsp+496]
    vmovdqu [rsp+176], ymm8
    vpbroadcastw ymm8, word [rsp+498]
    vmovdqu [rsp+208], ymm8
    vpbroadcastw ymm8, word [rsp+500]
    vmovdqu [rsp+240], ymm8
    vpbroadcastw ymm8, word [rsp+502]
    vmovdqu [rsp+272], ymm8
    vpbroadcastw ymm8, word [rsp+504]
    vmovdqu [rsp+304], ymm8
    vpbroadcastw ymm8, word [rsp+506]
    vmovdqu [rsp+336], ymm8
    vpbroadcastw ymm8, word [rsp+508]
    vmovdqu [rsp+368], ymm8
    vpbroadcastw ymm8, word [rsp+510]
    vmovdqu [rsp+400], ymm8
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    mov eax, 0x0F0F0F0F
    vmovd xmm8, eax
    vpbroadcastd ymm11, xmm8
    ; ---- 4 x 64 weights: dot32 scaled by integer sv in vpmaddwd, int32 accum ----
    vmovdqu ymm8, [rdi + 16]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    vpmaddubsw ymm12, ymm9, [r8 + 0]
    vpmaddwd ymm12, ymm12, [rsp+176]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm10, [r8 + 32]
    vpmaddwd ymm12, ymm12, [rsp+208]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm9, [r9 + 0]
    vpmaddwd ymm12, ymm12, [rsp+176]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm10, [r9 + 32]
    vpmaddwd ymm12, ymm12, [rsp+208]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm9, [r10 + 0]
    vpmaddwd ymm12, ymm12, [rsp+176]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm10, [r10 + 32]
    vpmaddwd ymm12, ymm12, [rsp+208]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm9, [r11 + 0]
    vpmaddwd ymm12, ymm12, [rsp+176]
    vpaddd ymm7, ymm7, ymm12
    vpmaddubsw ymm12, ymm10, [r11 + 32]
    vpmaddwd ymm12, ymm12, [rsp+208]
    vpaddd ymm7, ymm7, ymm12
    vmovdqu ymm8, [rdi + 48]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    vpmaddubsw ymm12, ymm9, [r8 + 64]
    vpmaddwd ymm12, ymm12, [rsp+240]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm10, [r8 + 96]
    vpmaddwd ymm12, ymm12, [rsp+272]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm9, [r9 + 64]
    vpmaddwd ymm12, ymm12, [rsp+240]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm10, [r9 + 96]
    vpmaddwd ymm12, ymm12, [rsp+272]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm9, [r10 + 64]
    vpmaddwd ymm12, ymm12, [rsp+240]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm10, [r10 + 96]
    vpmaddwd ymm12, ymm12, [rsp+272]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm9, [r11 + 64]
    vpmaddwd ymm12, ymm12, [rsp+240]
    vpaddd ymm7, ymm7, ymm12
    vpmaddubsw ymm12, ymm10, [r11 + 96]
    vpmaddwd ymm12, ymm12, [rsp+272]
    vpaddd ymm7, ymm7, ymm12
    vmovdqu ymm8, [rdi + 80]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    vpmaddubsw ymm12, ymm9, [r8 + 128]
    vpmaddwd ymm12, ymm12, [rsp+304]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm10, [r8 + 160]
    vpmaddwd ymm12, ymm12, [rsp+336]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm9, [r9 + 128]
    vpmaddwd ymm12, ymm12, [rsp+304]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm10, [r9 + 160]
    vpmaddwd ymm12, ymm12, [rsp+336]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm9, [r10 + 128]
    vpmaddwd ymm12, ymm12, [rsp+304]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm10, [r10 + 160]
    vpmaddwd ymm12, ymm12, [rsp+336]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm9, [r11 + 128]
    vpmaddwd ymm12, ymm12, [rsp+304]
    vpaddd ymm7, ymm7, ymm12
    vpmaddubsw ymm12, ymm10, [r11 + 160]
    vpmaddwd ymm12, ymm12, [rsp+336]
    vpaddd ymm7, ymm7, ymm12
    vmovdqu ymm8, [rdi + 112]
    vpand ymm9, ymm8, ymm11
    vpsrlw ymm10, ymm8, 4
    vpand ymm10, ymm10, ymm11
    vpmaddubsw ymm12, ymm9, [r8 + 192]
    vpmaddwd ymm12, ymm12, [rsp+368]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm10, [r8 + 224]
    vpmaddwd ymm12, ymm12, [rsp+400]
    vpaddd ymm4, ymm4, ymm12
    vpmaddubsw ymm12, ymm9, [r9 + 192]
    vpmaddwd ymm12, ymm12, [rsp+368]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm10, [r9 + 224]
    vpmaddwd ymm12, ymm12, [rsp+400]
    vpaddd ymm5, ymm5, ymm12
    vpmaddubsw ymm12, ymm9, [r10 + 192]
    vpmaddwd ymm12, ymm12, [rsp+368]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm10, [r10 + 224]
    vpmaddwd ymm12, ymm12, [rsp+400]
    vpaddd ymm6, ymm6, ymm12
    vpmaddubsw ymm12, ymm9, [r11 + 192]
    vpmaddwd ymm12, ymm12, [rsp+368]
    vpaddd ymm7, ymm7, ymm12
    vpmaddubsw ymm12, ymm10, [r11 + 224]
    vpmaddwd ymm12, ymm12, [rsp+400]
    vpaddd ymm7, ymm7, ymm12
    ; ---- per-token: convert scaled integer dot once, apply dw*x.d; subtract min term ----
    vbroadcastss ymm8, [r8+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm0, ymm11, [r8+324]
    vbroadcastss ymm8, [r9+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm5
    vfmadd231ps ymm1, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm1, ymm11, [r9+324]
    vbroadcastss ymm8, [r10+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm6
    vfmadd231ps ymm2, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm2, ymm11, [r10+324]
    vbroadcastss ymm8, [r11+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm7
    vfmadd231ps ymm3, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm3, ymm11, [r11+324]
    add rdi, 144
    add r8, 384
    add r9, 384
    add r10, 384
    add r11, 384
    dec r12
    jnz %%block_loop
    cmp rsi, 1
    jne %%store_all
    cmp qword [rsp+152], 4
    je %%store_all
    FUSED_STORE 0, ymm0, xmm0
    cmp qword [rsp+152], 2
    jb %%store_done
    FUSED_STORE 1, ymm1, xmm1
    cmp qword [rsp+152], 3
    jb %%store_done
    FUSED_STORE 2, ymm2, xmm2
    jmp %%store_done
%%store_all:
    FUSED_STORE 0, ymm0, xmm0
    FUSED_STORE 1, ymm1, xmm1
    FUSED_STORE 2, ymm2, xmm2
    FUSED_STORE 3, ymm3, xmm3
%%store_done:
    mov rax, [rsp+144]
    lea rbp, [rbp + rax*4]
    lea rbx, [rbx + r15*4]
    dec rsi
    jnz %%group_loop
    add qword [rsp+136], 4
    dec r13
    jnz %%row_loop
%%done:
    FUSED_EPILOGUE
%endmacro
%macro FUSED_Q5K_BODY 0
    FUSED_PROLOGUE
    FUSED_COMMON_SETUP
%%row_loop:
    test r13, r13
    jz %%done
    mov r14, rdi
    mov rbx, [rsp+128]
    mov rbp, [rsp+136]
    mov rsi, [rsp+160]
%%group_loop:
    mov rdi, r14
    mov r8, rbx
    lea r9, [r8+r15]
    lea r10, [r8+r15*2]
    lea r11, [r10+r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    mov r12, [rsp+168]
%%block_loop:
    prefetcht0 [rdi+176]
    prefetcht0 [rdi+352]
    ; ---- Q5_K: decode sc[8]/mv[8] bytes ----
    vmovdqu xmm4, [rdi+4]
    vpand xmm5, xmm4, [q5_mask_loA]
    vpshufb xmm8, xmm4, [q5_shuf_C_hi]
    vpand xmm8, xmm8, [c0F]
    vpshufb xmm10, xmm4, [q5_shuf_A_hi]
    vpand xmm10, xmm10, [cC0]
    vpsrlw xmm10, xmm10, 2
    vpor xmm8, xmm8, xmm10
    vpor xmm5, xmm5, xmm8
    vpshufb xmm12, xmm4, [q5_shuf_B_lo]
    vpand xmm12, xmm12, [c3F]
    vpshufb xmm8, xmm4, [q5_shuf_C_hi]
    vpand xmm8, xmm8, [cF0]
    vpsrlw xmm8, xmm8, 4
    vpshufb xmm10, xmm4, [q5_shuf_B_hi]
    vpand xmm10, xmm10, [cC0]
    vpsrlw xmm10, xmm10, 2
    vpor xmm8, xmm8, xmm10
    vpor xmm12, xmm12, xmm8
    ; sc bytes -> int16[8] scratch, then 8 broadcast 16-bit scale vectors
    vpmovzxbw xmm8, xmm5
    vmovdqu [rsp+496], xmm8
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    movzx eax, word [rdi+2]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    ; mc_base = dmin * mv[8] float vector -> [rsp+432]
    vpmovzxbd ymm6, xmm12
    vcvtdq2ps ymm6, ymm6
    vbroadcastss ymm7, xmm5
    vmulps ymm6, ymm6, ymm7
    vmovdqu [rsp+432], ymm6
    ; dw broadcast vector -> [rsp+464]
    vbroadcastss ymm7, xmm4
    vmovdqu [rsp+464], ymm7
    vpbroadcastw ymm8, word [rsp+496]
    vmovdqu [rsp+176], ymm8
    vpbroadcastw ymm8, word [rsp+498]
    vmovdqu [rsp+208], ymm8
    vpbroadcastw ymm8, word [rsp+500]
    vmovdqu [rsp+240], ymm8
    vpbroadcastw ymm8, word [rsp+502]
    vmovdqu [rsp+272], ymm8
    vpbroadcastw ymm8, word [rsp+504]
    vmovdqu [rsp+304], ymm8
    vpbroadcastw ymm8, word [rsp+506]
    vmovdqu [rsp+336], ymm8
    vpbroadcastw ymm8, word [rsp+508]
    vmovdqu [rsp+368], ymm8
    vpbroadcastw ymm8, word [rsp+510]
    vmovdqu [rsp+400], ymm8
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    mov eax, 0x0F0F0F0F
    vmovd xmm8, eax
    vpbroadcastd ymm15, xmm8
    mov eax, 0x10101010
    vmovd xmm8, eax
    vpbroadcastd ymm14, xmm8
    vmovdqu ymm13, [rdi+16]            ; qh
    ; ---- 8 x 32 5-bit weights: integer sv inside vpmaddwd, int32 accum ----
    vmovdqu ymm12, [rdi + 48]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 0]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 0]
    vpmaddwd ymm10, ymm10, [rsp+176]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 0]
    vpmaddwd ymm10, ymm10, [rsp+176]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 0]
    vpmaddwd ymm10, ymm10, [rsp+176]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 0]
    vpmaddwd ymm10, ymm10, [rsp+176]
    vpaddd ymm7, ymm7, ymm10
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 1]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 32]
    vpmaddwd ymm10, ymm10, [rsp+208]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 32]
    vpmaddwd ymm10, ymm10, [rsp+208]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 32]
    vpmaddwd ymm10, ymm10, [rsp+208]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 32]
    vpmaddwd ymm10, ymm10, [rsp+208]
    vpaddd ymm7, ymm7, ymm10
    vmovdqu ymm12, [rdi + 80]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 2]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 64]
    vpmaddwd ymm10, ymm10, [rsp+240]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 64]
    vpmaddwd ymm10, ymm10, [rsp+240]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 64]
    vpmaddwd ymm10, ymm10, [rsp+240]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 64]
    vpmaddwd ymm10, ymm10, [rsp+240]
    vpaddd ymm7, ymm7, ymm10
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 3]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 96]
    vpmaddwd ymm10, ymm10, [rsp+272]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 96]
    vpmaddwd ymm10, ymm10, [rsp+272]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 96]
    vpmaddwd ymm10, ymm10, [rsp+272]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 96]
    vpmaddwd ymm10, ymm10, [rsp+272]
    vpaddd ymm7, ymm7, ymm10
    vmovdqu ymm12, [rdi + 112]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 4]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 128]
    vpmaddwd ymm10, ymm10, [rsp+304]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 128]
    vpmaddwd ymm10, ymm10, [rsp+304]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 128]
    vpmaddwd ymm10, ymm10, [rsp+304]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 128]
    vpmaddwd ymm10, ymm10, [rsp+304]
    vpaddd ymm7, ymm7, ymm10
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 5]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 160]
    vpmaddwd ymm10, ymm10, [rsp+336]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 160]
    vpmaddwd ymm10, ymm10, [rsp+336]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 160]
    vpmaddwd ymm10, ymm10, [rsp+336]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 160]
    vpmaddwd ymm10, ymm10, [rsp+336]
    vpaddd ymm7, ymm7, ymm10
    vmovdqu ymm12, [rdi + 144]
    vpand ymm8, ymm12, ymm15
    vpbroadcastb ymm9, [q5_bits + 6]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 192]
    vpmaddwd ymm10, ymm10, [rsp+368]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 192]
    vpmaddwd ymm10, ymm10, [rsp+368]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 192]
    vpmaddwd ymm10, ymm10, [rsp+368]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 192]
    vpmaddwd ymm10, ymm10, [rsp+368]
    vpaddd ymm7, ymm7, ymm10
    vpsrlw ymm8, ymm12, 4
    vpand ymm8, ymm8, ymm15
    vpbroadcastb ymm9, [q5_bits + 7]
    vpand ymm10, ymm13, ymm9
    vpcmpeqb ymm10, ymm10, ymm9
    vpand ymm10, ymm10, ymm14
    vpor ymm8, ymm8, ymm10
    vpmaddubsw ymm10, ymm8, [r8 + 224]
    vpmaddwd ymm10, ymm10, [rsp+400]
    vpaddd ymm4, ymm4, ymm10
    vpmaddubsw ymm10, ymm8, [r9 + 224]
    vpmaddwd ymm10, ymm10, [rsp+400]
    vpaddd ymm5, ymm5, ymm10
    vpmaddubsw ymm10, ymm8, [r10 + 224]
    vpmaddwd ymm10, ymm10, [rsp+400]
    vpaddd ymm6, ymm6, ymm10
    vpmaddubsw ymm10, ymm8, [r11 + 224]
    vpmaddwd ymm10, ymm10, [rsp+400]
    vpaddd ymm7, ymm7, ymm10
    ; ---- per-token: convert scaled int dot once, apply dw*x.d; subtract min term ----
    vbroadcastss ymm8, [r8+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm0, ymm11, [r8+324]
    vbroadcastss ymm8, [r9+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm5
    vfmadd231ps ymm1, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm1, ymm11, [r9+324]
    vbroadcastss ymm8, [r10+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm6
    vfmadd231ps ymm2, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm2, ymm11, [r10+324]
    vbroadcastss ymm8, [r11+256]
    vmulps ymm9, ymm8, [rsp+464]
    vcvtdq2ps ymm10, ymm7
    vfmadd231ps ymm3, ymm10, ymm9
    vmulps ymm11, ymm8, [rsp+432]
    vfnmadd231ps ymm3, ymm11, [r11+324]
    add rdi, 176
    add r8, 384
    add r9, 384
    add r10, 384
    add r11, 384
    dec r12
    jnz %%block_loop
    cmp rsi, 1
    jne %%store_all
    cmp qword [rsp+152], 4
    je %%store_all
    FUSED_STORE 0, ymm0, xmm0
    cmp qword [rsp+152], 2
    jb %%store_done
    FUSED_STORE 1, ymm1, xmm1
    cmp qword [rsp+152], 3
    jb %%store_done
    FUSED_STORE 2, ymm2, xmm2
    jmp %%store_done
%%store_all:
    FUSED_STORE 0, ymm0, xmm0
    FUSED_STORE 1, ymm1, xmm1
    FUSED_STORE 2, ymm2, xmm2
    FUSED_STORE 3, ymm3, xmm3
%%store_done:
    mov rax, [rsp+144]
    lea rbp, [rbp + rax*4]
    lea rbx, [rbx + r15*4]
    dec rsi
    jnz %%group_loop
    add qword [rsp+136], 4
    dec r13
    jnz %%row_loop
%%done:
    FUSED_EPILOGUE
%endmacro

global gemv_q4k_q8k_multi_g
gemv_q4k_q8k_multi_g:
    FUSED_Q4K_BODY

global gemv_q5k_q8k_multi_g
gemv_q5k_q8k_multi_g:
    FUSED_Q5K_BODY
; Q5_K x Q8_K: gemv_q5k_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
; Q5_K block 176B: d@0(2) dmin@2(2) scales@4(12) qh@16(32) qs@48(128)
; ============================================================================
global gemv_q5k_q8k_f32
gemv_q5k_q8k_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE_Q8K
    mov rdi, rcx
    mov rsi, rdx
    mov eax, 0x0F0F0F0F
    vmovd xmm10, eax
    vpbroadcastd ymm10, xmm10
    mov eax, 0x00010001
    vmovd xmm11, eax
    vpbroadcastd ymm11, xmm11
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm7, ymm7, ymm7
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm6, ymm6, ymm6
    mov r14, r10
    mov r15, rsi
.block_loop:
    prefetcht0 [rdi+176]
    prefetcht0 [rdi+352]
    prefetcht0 [rdi+352]
    ; ---- scale decode (uses only xmm4/5/12/14/15; accumulators untouched) ----
    vmovdqu xmm4, [rdi+4]
    ; sc: low nibble-group bytes0..3 = A & 63, bytes4..7 = (C & 0x0F) | ((A & 0xC0) >> 2)
    vpand xmm5, xmm4, [q5_mask_loA]
    vpshufb xmm14, xmm4, [q5_shuf_C_hi]
    vpand xmm14, xmm14, [c0F]
    vpshufb xmm15, xmm4, [q5_shuf_A_hi]
    vpand xmm15, xmm15, [cC0]
    vpsrlw xmm15, xmm15, 2
    vpor xmm14, xmm14, xmm15
    vpor xmm5, xmm5, xmm14
    ; mc: bytes0..3 = B & 63, bytes4..7 = ((C & 0xF0) >> 4) | ((B & 0xC0) >> 2)
    vpshufb xmm12, xmm4, [q5_shuf_B_lo]
    vpand xmm12, xmm12, [c3F]
    vpshufb xmm14, xmm4, [q5_shuf_C_hi]
    vpand xmm14, xmm14, [cF0]
    vpsrlw xmm14, xmm14, 4
    vpshufb xmm15, xmm4, [q5_shuf_B_hi]
    vpand xmm15, xmm15, [cC0]
    vpsrlw xmm15, xmm15, 2
    vpor xmm14, xmm14, xmm15
    vpor xmm12, xmm12, xmm14
    ; d, dmin, xd
    movzx eax, word [rdi]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    movzx eax, word [rdi+2]
    vmovd xmm2, eax
    vcvtph2ps xmm2, xmm2
    vmovss xmm3, [r15+256]
    vmulss xmm1, xmm1, xmm3
    vmulss xmm2, xmm2, xmm3
    ; min accumulator (ymm6) first; mc vector is in xmm12
    vbroadcastss ymm14, xmm2
    vpmovzxbd ymm15, xmm12
    vcvtdq2ps ymm15, ymm15
    vmulps ymm15, ymm15, ymm14
    vfmadd231ps ymm6, ymm15, [r15+324]
    ; sc floats -> [rsp]
    vbroadcastss ymm14, xmm1
    vpmovzxbd ymm12, xmm5
    vcvtdq2ps ymm12, ymm12
    vmulps ymm12, ymm12, ymm14
    vmovups [rsp+0], ymm12
    ; ---- qh vector ----
    vmovdqu ymm13, [rdi+16]
    %assign g 0
    %rep 4
      ; low sub-block: qh bit (2g)
      vpbroadcastb ymm4, [q5_bits + 2*g]
      vpand ymm5, ymm13, ymm4
      vpcmpeqb ymm5, ymm5, ymm4
      vpand ymm5, ymm5, [q5_sixteen]
      vmovdqu ymm2, [rdi + 48 + g*32]
      vpand ymm2, ymm2, ymm10
      vpor ymm2, ymm2, ymm5
      vpmaddubsw ymm5, ymm2, [r15 + (2*g)*32]
      vpmaddwd ymm5, ymm5, ymm11
      vcvtdq2ps ymm5, ymm5
      vbroadcastss ymm14, [rsp + 8*g]
      %if (g % 2) == 0
        vfmadd231ps ymm0, ymm5, ymm14
      %else
        vfmadd231ps ymm8, ymm5, ymm14
      %endif
      ; high sub-block: qh bit (2g+1)
      vpbroadcastb ymm4, [q5_bits + 2*g + 1]
      vpand ymm5, ymm13, ymm4
      vpcmpeqb ymm5, ymm5, ymm4
      vpand ymm5, ymm5, [q5_sixteen]
      vmovdqu ymm3, [rdi + 48 + g*32]
      vpsrlw ymm3, ymm3, 4
      vpand ymm3, ymm3, ymm10
      vpor ymm3, ymm3, ymm5
      vpmaddubsw ymm5, ymm3, [r15 + (2*g+1)*32]
      vpmaddwd ymm5, ymm5, ymm11
      vcvtdq2ps ymm5, ymm5
      vbroadcastss ymm14, [rsp + 8*g + 4]
      %if (g % 2) == 0
        vfmadd231ps ymm7, ymm5, ymm14
      %else
        vfmadd231ps ymm9, ymm5, ymm14
      %endif
      %assign g g+1
    %endrep
    add rdi, 176
    add r15, 384
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm7
    vaddps ymm8, ymm8, ymm9
    vaddps ymm0, ymm8, ymm0
    HSUM_PS
    HSUM_Y ymm6, xmm6
    vsubss xmm0, xmm0, xmm15
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE_Q8K
.early:
    ret

; ============================================================================
; IQ4_XS x Q8_K: gemv_iq4xs_q8k_f32(rcx=w, rdx=xq, r8=y, r9=n_in, [rsp+40]=n_out)
; IQ4_XS block 136B: d@0(2) scales_h@2(2) scales_l@4(4) qs@8(128)
; ============================================================================
%macro IQ4_SUB 2 ; acc, j
    vmovdqu xmm2, [rdi + 8 + 16*%2]
    vpand xmm3, xmm2, [c0F]
    vpsrlw xmm4, xmm2, 4
    vpand xmm4, xmm4, [c0F]
    vpshufb xmm3, xmm12, xmm3
    vpshufb xmm4, xmm12, xmm4
    vinserti128 ymm2, ymm3, xmm4, 1
    vmovdqu ymm3, [r15 + 32*%2]
    vpsignb ymm4, ymm3, ymm2
    vpsignb ymm2, ymm2, ymm2
    vpmaddubsw ymm2, ymm2, ymm4
    vpmaddwd ymm2, ymm2, ymm11
    vcvtdq2ps ymm2, ymm2
    vbroadcastss ymm13, [rsp + 4*%2]
    vfmadd231ps %1, ymm2, ymm13
%endmacro

; IQ4_XS x Q8_K multi1..4: contiguous xq_base (M * nblocks * 384), row-major y (M n_out)
global gemv_iq4xs_q8k_multi1
gemv_iq4xs_q8k_multi1:
    MULTI_PROLOGUE
    MULTI_SETUP
    vmovdqu xmm12, [iq4_lut]
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+160]
    vxorps ymm0, ymm0, ymm0
    mov r12, [rsp+184]
.block_loop:
    prefetcht0 [rdi+136]
    prefetcht0 [rdi+272]
    vpbroadcastd xmm4, dword [rdi+4]
    vpand xmm5, xmm4, [c0F]
    vpsrlw xmm6, xmm4, 4
    vpand xmm6, xmm6, [c0F]
    vpunpcklbw xmm5, xmm5, xmm6
    vpmovzxbd ymm5, xmm5
    movzx eax, word [rdi+2]
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsrlvd ymm6, ymm6, [iq4_shifts]
    vpand ymm6, ymm6, [iq4_mask3]
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    mov eax, 32
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsubd ymm5, ymm5, ymm6
    vextracti128 xmm6, ymm5, 1
    vpackssdw xmm5, xmm5, xmm6
    vmovdqu [rsp+0], xmm5
    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm13, xmm6
    vxorps ymm4, ymm4, ymm4
    vmovdqu xmm8, [rdi + 8]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+0]
    vmovdqu ymm10, [r8 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 24]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+2]
    vmovdqu ymm10, [r8 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 40]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+4]
    vmovdqu ymm10, [r8 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 56]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+6]
    vmovdqu ymm10, [r8 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 72]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+8]
    vmovdqu ymm10, [r8 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 88]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+10]
    vmovdqu ymm10, [r8 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 104]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+12]
    vmovdqu ymm10, [r8 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu xmm8, [rdi + 120]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+14]
    vmovdqu ymm10, [r8 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vbroadcastss ymm11, [r8+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm11
    add rdi, 136
    add r8, 384
    dec r12
    jnz .block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    dec r13
    jnz .row_loop
.done:
    MULTI_EPILOGUE

global gemv_iq4xs_q8k_multi2
gemv_iq4xs_q8k_multi2:
    MULTI_PROLOGUE
    MULTI_SETUP
    vmovdqu xmm12, [iq4_lut]
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+160]
    lea r9, [r8 + r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    mov r12, [rsp+184]
.block_loop:
    prefetcht0 [rdi+136]
    prefetcht0 [rdi+272]
    vpbroadcastd xmm4, dword [rdi+4]
    vpand xmm5, xmm4, [c0F]
    vpsrlw xmm6, xmm4, 4
    vpand xmm6, xmm6, [c0F]
    vpunpcklbw xmm5, xmm5, xmm6
    vpmovzxbd ymm5, xmm5
    movzx eax, word [rdi+2]
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsrlvd ymm6, ymm6, [iq4_shifts]
    vpand ymm6, ymm6, [iq4_mask3]
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    mov eax, 32
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsubd ymm5, ymm5, ymm6
    vextracti128 xmm6, ymm5, 1
    vpackssdw xmm5, xmm5, xmm6
    vmovdqu [rsp+0], xmm5
    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm13, xmm6
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vmovdqu xmm8, [rdi + 8]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+0]
    vmovdqu ymm10, [r8 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 24]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+2]
    vmovdqu ymm10, [r8 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 40]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+4]
    vmovdqu ymm10, [r8 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 56]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+6]
    vmovdqu ymm10, [r8 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 72]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+8]
    vmovdqu ymm10, [r8 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 88]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+10]
    vmovdqu ymm10, [r8 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 104]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+12]
    vmovdqu ymm10, [r8 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu xmm8, [rdi + 120]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+14]
    vmovdqu ymm10, [r8 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vbroadcastss ymm11, [r8+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm11
    vbroadcastss ymm11, [r9+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm5
    vfmadd231ps ymm1, ymm10, ymm11
    add rdi, 136
    add r8, 384
    add r9, 384
    dec r12
    jnz .block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    MULTI_STORE_ACC 1, ymm1, xmm1
    dec r13
    jnz .row_loop
.done:
    MULTI_EPILOGUE

global gemv_iq4xs_q8k_multi3
gemv_iq4xs_q8k_multi3:
    MULTI_PROLOGUE
    MULTI_SETUP
    vmovdqu xmm12, [iq4_lut]
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+160]
    lea r9, [r8 + r15]
    lea r10, [r8 + r15*2]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    mov r12, [rsp+184]
.block_loop:
    prefetcht0 [rdi+136]
    prefetcht0 [rdi+272]
    vpbroadcastd xmm4, dword [rdi+4]
    vpand xmm5, xmm4, [c0F]
    vpsrlw xmm6, xmm4, 4
    vpand xmm6, xmm6, [c0F]
    vpunpcklbw xmm5, xmm5, xmm6
    vpmovzxbd ymm5, xmm5
    movzx eax, word [rdi+2]
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsrlvd ymm6, ymm6, [iq4_shifts]
    vpand ymm6, ymm6, [iq4_mask3]
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    mov eax, 32
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsubd ymm5, ymm5, ymm6
    vextracti128 xmm6, ymm5, 1
    vpackssdw xmm5, xmm5, xmm6
    vmovdqu [rsp+0], xmm5
    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm13, xmm6
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vmovdqu xmm8, [rdi + 8]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+0]
    vmovdqu ymm10, [r8 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 24]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+2]
    vmovdqu ymm10, [r8 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 40]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+4]
    vmovdqu ymm10, [r8 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 56]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+6]
    vmovdqu ymm10, [r8 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 72]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+8]
    vmovdqu ymm10, [r8 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 88]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+10]
    vmovdqu ymm10, [r8 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 104]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+12]
    vmovdqu ymm10, [r8 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu xmm8, [rdi + 120]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+14]
    vmovdqu ymm10, [r8 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vbroadcastss ymm11, [r8+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm11
    vbroadcastss ymm11, [r9+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm5
    vfmadd231ps ymm1, ymm10, ymm11
    vbroadcastss ymm11, [r10+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm6
    vfmadd231ps ymm2, ymm10, ymm11
    add rdi, 136
    add r8, 384
    add r9, 384
    add r10, 384
    dec r12
    jnz .block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    MULTI_STORE_ACC 1, ymm1, xmm1
    MULTI_STORE_ACC 2, ymm2, xmm2
    dec r13
    jnz .row_loop
.done:
    MULTI_EPILOGUE

global gemv_iq4xs_q8k_multi4
gemv_iq4xs_q8k_multi4:
    MULTI_PROLOGUE
    MULTI_SETUP
    vmovdqu xmm12, [iq4_lut]
.row_loop:
    test r13, r13
    jz .done
    mov r8, [rsp+160]
    lea r9, [r8 + r15]
    lea r10, [r8 + r15*2]
    lea r11, [r10 + r15]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    mov r12, [rsp+184]
.block_loop:
    prefetcht0 [rdi+136]
    prefetcht0 [rdi+272]
    vpbroadcastd xmm4, dword [rdi+4]
    vpand xmm5, xmm4, [c0F]
    vpsrlw xmm6, xmm4, 4
    vpand xmm6, xmm6, [c0F]
    vpunpcklbw xmm5, xmm5, xmm6
    vpmovzxbd ymm5, xmm5
    movzx eax, word [rdi+2]
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsrlvd ymm6, ymm6, [iq4_shifts]
    vpand ymm6, ymm6, [iq4_mask3]
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    mov eax, 32
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsubd ymm5, ymm5, ymm6
    vextracti128 xmm6, ymm5, 1
    vpackssdw xmm5, xmm5, xmm6
    vmovdqu [rsp+0], xmm5
    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm13, xmm6
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    vmovdqu xmm8, [rdi + 8]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+0]
    vmovdqu ymm10, [r8 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 0]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 24]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+2]
    vmovdqu ymm10, [r8 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 32]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 40]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+4]
    vmovdqu ymm10, [r8 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 64]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 56]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+6]
    vmovdqu ymm10, [r8 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 96]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 72]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+8]
    vmovdqu ymm10, [r8 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 128]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 88]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+10]
    vmovdqu ymm10, [r8 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 160]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 104]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+12]
    vmovdqu ymm10, [r8 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 192]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vmovdqu xmm8, [rdi + 120]
    vpand xmm9, xmm8, [c0F]
    vpsrlw xmm10, xmm8, 4
    vpand xmm10, xmm10, [c0F]
    vpshufb xmm9, xmm12, xmm9
    vpshufb xmm10, xmm12, xmm10
    vinserti128 ymm8, ymm9, xmm10, 1
    vpabsb ymm9, ymm8
    vpbroadcastw ymm11, word [rsp+14]
    vmovdqu ymm10, [r8 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm4, ymm4, ymm10
    vmovdqu ymm10, [r9 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm5, ymm5, ymm10
    vmovdqu ymm10, [r10 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm6, ymm6, ymm10
    vmovdqu ymm10, [r11 + 224]
    vpsignb ymm10, ymm10, ymm8
    vpmaddubsw ymm10, ymm9, ymm10
    vpmaddwd ymm10, ymm10, ymm11
    vpaddd ymm7, ymm7, ymm10
    vbroadcastss ymm11, [r8+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm4
    vfmadd231ps ymm0, ymm10, ymm11
    vbroadcastss ymm11, [r9+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm5
    vfmadd231ps ymm1, ymm10, ymm11
    vbroadcastss ymm11, [r10+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm6
    vfmadd231ps ymm2, ymm10, ymm11
    vbroadcastss ymm11, [r11+256]
    vmulps ymm11, ymm11, ymm13
    vcvtdq2ps ymm10, ymm7
    vfmadd231ps ymm3, ymm10, ymm11
    add rdi, 136
    add r8, 384
    add r9, 384
    add r10, 384
    add r11, 384
    dec r12
    jnz .block_loop
    MULTI_STORE_ACC 0, ymm0, xmm0
    MULTI_STORE_ACC 1, ymm1, xmm1
    MULTI_STORE_ACC 2, ymm2, xmm2
    MULTI_STORE_ACC 3, ymm3, xmm3
    dec r13
    jnz .row_loop
.done:
    MULTI_EPILOGUE
global gemv_iq4xs_q8k_f32
gemv_iq4xs_q8k_f32:
    mov rax, r9
    mov r11, [rsp+40]
    shr rax, 8
    mov r10, rax
    test r10, r10
    jz .early
    PROLOGUE_Q8K
    mov rdi, rcx
    mov rsi, rdx
    mov eax, 0x00010001
    vmovd xmm11, eax
    vpbroadcastd ymm11, xmm11
    vmovdqu xmm12, [iq4_lut]
.row_loop:
    test r11, r11
    jz .done
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    mov r14, r10
    mov r15, rsi
.block_loop:
    prefetcht0 [rdi+136]
    prefetcht0 [rdi+272]
    ; ---- 8 sub-block scales -> floats at [rsp] ----
    vpbroadcastd xmm4, dword [rdi+4]      ; scales_l bytes
    vpand xmm5, xmm4, [c0F]
    vpsrlw xmm6, xmm4, 4
    vpand xmm6, xmm6, [c0F]
    vpunpcklbw xmm5, xmm5, xmm6           ; n0..n7 bytes
    vpmovzxbd ymm5, xmm5
    movzx eax, word [rdi+2]
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpsrlvd ymm6, ymm6, [iq4_shifts]
    vpand ymm6, ymm6, [iq4_mask3]
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    vcvtdq2ps ymm5, ymm5
    vsubps ymm5, ymm5, [c32f8]
    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmulss xmm4, xmm4, [r15+256]
    vbroadcastss ymm13, xmm4
    vmulps ymm5, ymm5, ymm13
    vmovups [rsp+0], ymm5
    ; ---- 8 sub-blocks ----
    IQ4_SUB ymm0, 0
    IQ4_SUB ymm1, 1
    IQ4_SUB ymm0, 2
    IQ4_SUB ymm1, 3
    IQ4_SUB ymm0, 4
    IQ4_SUB ymm1, 5
    IQ4_SUB ymm0, 6
    IQ4_SUB ymm1, 7
    add rdi, 136
    add r15, 384
    dec r14
    jnz .block_loop
    vaddps ymm0, ymm0, ymm1
    HSUM_PS
    vmovss [r8], xmm0
    add r8, 4
    dec r11
    jmp .row_loop
.done:
    EPILOGUE_Q8K
.early:
    ret