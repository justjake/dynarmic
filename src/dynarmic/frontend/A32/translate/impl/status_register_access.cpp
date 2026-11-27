/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/bit/bit_field.hpp>

#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"

namespace Dynarmic::A32 {

// CPS<effect> <iflags>{, #<mode>}
// CPS #<mode>
bool TranslatorVisitor::arm_CPS(Imm<2> imod, bool mmod, bool A, bool I, bool F, Imm<5> mode) {
    u32 affect_mask = 0;
    if (A) affect_mask |= (1 << 8);
    if (I) affect_mask |= (1 << 7);
    if (F) affect_mask |= (1 << 6);

    const u8 imod_val = imod.ZeroExtend();
    if (imod_val == 0 && !mmod) {
        return true;
    }

    auto cpsr = ir.GetCpsr();
    if (imod_val == 2) { // CPSIE: clear flags
        cpsr = ir.And(cpsr, ir.Imm32(~affect_mask));
    } else if (imod_val == 3) { // CPSID: set flags
        cpsr = ir.Or(cpsr, ir.Imm32(affect_mask));
    }

    if (mmod) {
        cpsr = ir.And(cpsr, ir.Imm32(~0x1Fu));
        cpsr = ir.Or(cpsr, ir.Imm32(mode.ZeroExtend() & 0x1F));
    }

    ir.SetCpsr(cpsr);
    ir.BranchWritePC(ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::FastDispatchHint{}});
    return false;
}

// MRS<c> <Rd>, <spec_reg>
bool TranslatorVisitor::arm_MRS(Cond cond, bool R, Reg d) {
    if (d == Reg::PC) {
        return UnpredictableInstruction();
    }

    if (!ArmConditionPassed(cond)) {
        return true;
    }

    if (R) {
        ir.SetRegister(d, ir.GetSpsr());
    } else {
        ir.SetRegister(d, ir.GetCpsr());
    }
    return true;
}

// MSR<c> <spec_reg>, #<const>
bool TranslatorVisitor::arm_MSR_imm(Cond cond, bool R, unsigned mask, int rotate, Imm<8> imm8) {
    ASSERT_MSG(mask != 0, "Decode error");

    if (!ArmConditionPassed(cond)) {
        return true;
    }

    const u32 imm32 = ArmExpandImm(rotate, imm8);

    if (R) {
        u32 spsr_mask = 0;
        if (mask & 1) spsr_mask |= 0x000000FF;
        if (mask & 2) spsr_mask |= 0x0000FF00;
        if (mask & 4) spsr_mask |= 0x00FF0000;
        if (mask & 8) spsr_mask |= 0xFF000000;
        if (spsr_mask == 0xFFFFFFFF) {
            ir.SetSpsr(ir.Imm32(imm32));
        } else {
            const auto old_spsr = ir.And(ir.GetSpsr(), ir.Imm32(~spsr_mask));
            const auto new_spsr = ir.Imm32(imm32 & spsr_mask);
            ir.SetSpsr(ir.Or(old_spsr, new_spsr));
        }
        return true;
    }

    if ((mask & 3) == 0) {
        if (mask & 8) {
            ir.SetCpsrNZCVQ(ir.Imm32(imm32 & 0xF8000000));
        }
        if (mask & 4) {
            ir.SetGEFlagsCompressed(ir.Imm32(imm32 & 0x000F0000));
        }
        return true;
    }

    u32 cpsr_mask = 0;
    if (mask & 1) cpsr_mask |= 0x000000FF;
    if (mask & 2) cpsr_mask |= 0x0000FF00;
    if (mask & 4) cpsr_mask |= 0x00FF0000;
    if (mask & 8) cpsr_mask |= 0xFF000000;

    const auto old_cpsr = ir.And(ir.GetCpsr(), ir.Imm32(~cpsr_mask));
    const auto new_cpsr = ir.Imm32(imm32 & cpsr_mask);
    ir.SetCpsr(ir.Or(old_cpsr, new_cpsr));
    ir.BranchWritePC(ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::FastDispatchHint{}});
    return false;
}

// MSR<c> <spec_reg>, <Rn>
bool TranslatorVisitor::arm_MSR_reg(Cond cond, bool R, unsigned mask, Reg n) {
    if (mask == 0) {
        return UnpredictableInstruction();
    }

    if (n == Reg::PC) {
        return UnpredictableInstruction();
    }

    if (!ArmConditionPassed(cond)) {
        return true;
    }

    const auto value = ir.GetRegister(n);

    if (R) {
        u32 spsr_mask = 0;
        if (mask & 1) spsr_mask |= 0x000000FF;
        if (mask & 2) spsr_mask |= 0x0000FF00;
        if (mask & 4) spsr_mask |= 0x00FF0000;
        if (mask & 8) spsr_mask |= 0xFF000000;
        if (spsr_mask == 0xFFFFFFFF) {
            ir.SetSpsr(value);
        } else {
            const auto old_spsr = ir.And(ir.GetSpsr(), ir.Imm32(~spsr_mask));
            const auto new_spsr = ir.And(value, ir.Imm32(spsr_mask));
            ir.SetSpsr(ir.Or(old_spsr, new_spsr));
        }
        return true;
    }

    if ((mask & 3) == 0) {
        if (mask & 8) {
            ir.SetCpsrNZCVQ(ir.And(value, ir.Imm32(0xF8000000)));
        }
        if (mask & 4) {
            ir.SetGEFlagsCompressed(ir.And(value, ir.Imm32(0x000F0000)));
        }
        return true;
    }

    u32 cpsr_mask = 0;
    if (mask & 1) cpsr_mask |= 0x000000FF;
    if (mask & 2) cpsr_mask |= 0x0000FF00;
    if (mask & 4) cpsr_mask |= 0x00FF0000;
    if (mask & 8) cpsr_mask |= 0xFF000000;

    const auto old_cpsr = ir.And(ir.GetCpsr(), ir.Imm32(~cpsr_mask));
    const auto new_cpsr = ir.And(value, ir.Imm32(cpsr_mask));
    ir.SetCpsr(ir.Or(old_cpsr, new_cpsr));
    ir.BranchWritePC(ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::FastDispatchHint{}});
    return false;
}

// RFE{<amode>} <Rn>{!}
bool TranslatorVisitor::arm_RFE() {
    return InterpretThisInstruction();
}

// SETEND <endian_specifier>
bool TranslatorVisitor::arm_SETEND(bool E) {
    ir.SetTerm(IR::Term::LinkBlock{ir.current_location.AdvancePC(4).SetEFlag(E)});
    return false;
}

// SRS{<amode>} SP{!}, #<mode>
bool TranslatorVisitor::arm_SRS() {
    return InterpretThisInstruction();
}

}  // namespace Dynarmic::A32
