/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"

namespace Dynarmic::A32 {

bool TranslatorVisitor::thumb32_BXJ(Reg m) {
    if (m == Reg::PC) {
        return UnpredictableInstruction();
    }

    return thumb16_BX(m);
}

bool TranslatorVisitor::thumb32_CLREX() {
    ir.ClearExclusive();
    return true;
}

bool TranslatorVisitor::thumb32_DMB(Imm<4> /*option*/) {
    ir.DataMemoryBarrier();
    return true;
}

bool TranslatorVisitor::thumb32_DSB(Imm<4> /*option*/) {
    ir.DataSynchronizationBarrier();
    return true;
}

bool TranslatorVisitor::thumb32_ISB(Imm<4> /*option*/) {
    ir.InstructionSynchronizationBarrier();
    ir.UpdateUpperLocationDescriptor();
    ir.BranchWritePC(ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::ReturnToDispatch{});
    return false;
}

bool TranslatorVisitor::thumb32_NOP() {
    return thumb16_NOP();
}

bool TranslatorVisitor::thumb32_SEV() {
    return thumb16_SEV();
}

bool TranslatorVisitor::thumb32_SEVL() {
    return thumb16_SEVL();
}

bool TranslatorVisitor::thumb32_UDF() {
    return thumb16_UDF();
}

bool TranslatorVisitor::thumb32_WFE() {
    return thumb16_WFE();
}

bool TranslatorVisitor::thumb32_WFI() {
    return thumb16_WFI();
}

bool TranslatorVisitor::thumb32_YIELD() {
    return thumb16_YIELD();
}

bool TranslatorVisitor::thumb32_MSR_reg(bool write_spsr, Reg n, Imm<4> mask) {
    if (mask == 0) {
        return UnpredictableInstruction();
    }

    if (n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto value = ir.GetRegister(n);
    const u8 m = mask.ZeroExtend();

    if (write_spsr) {
        u32 spsr_mask = 0;
        if (m & 1) spsr_mask |= 0x000000FF;
        if (m & 2) spsr_mask |= 0x0000FF00;
        if (m & 4) spsr_mask |= 0x00FF0000;
        if (m & 8) spsr_mask |= 0xFF000000;
        if (spsr_mask == 0xFFFFFFFF) {
            ir.SetSpsr(value);
        } else {
            const auto old_spsr = ir.And(ir.GetSpsr(), ir.Imm32(~spsr_mask));
            const auto new_spsr = ir.And(value, ir.Imm32(spsr_mask));
            ir.SetSpsr(ir.Or(old_spsr, new_spsr));
        }
        return true;
    }

    if ((m & 3) == 0) {
        if (m & 8) {
            ir.SetCpsrNZCVQ(ir.And(value, ir.Imm32(0xF8000000)));
        }
        if (m & 4) {
            ir.SetGEFlagsCompressed(ir.And(value, ir.Imm32(0x000F0000)));
        }
        return true;
    }

    u32 cpsr_mask = 0;
    if (m & 1) cpsr_mask |= 0x000000FF;
    if (m & 2) cpsr_mask |= 0x0000FF00;
    if (m & 4) cpsr_mask |= 0x00FF0000;
    if (m & 8) cpsr_mask |= 0xFF000000;

    const auto old_cpsr = ir.And(ir.GetCpsr(), ir.Imm32(~cpsr_mask));
    const auto new_cpsr = ir.And(value, ir.Imm32(cpsr_mask));
    ir.SetCpsr(ir.Or(old_cpsr, new_cpsr));
    ir.BranchWritePC(ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::FastDispatchHint{}});
    return false;
}

bool TranslatorVisitor::thumb32_MRS_reg(bool read_spsr, Reg d) {
    if (d == Reg::R15) {
        return UnpredictableInstruction();
    }

    if (read_spsr) {
        ir.SetRegister(d, ir.GetSpsr());
    } else {
        ir.SetRegister(d, ir.GetCpsr());
    }
    return true;
}

}  // namespace Dynarmic::A32
