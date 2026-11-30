/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/interface/A64/system_state.h"

#include "dynarmic/interface/A64/a64.h"

namespace Dynarmic::A64 {
namespace {

constexpr std::uint32_t daif = 0x3c0;
constexpr std::uint32_t nzcv = 0xf0000000;
constexpr std::uint32_t pan = 1 << 22;
constexpr std::uint32_t mode_mask = 0x1f;
constexpr std::uint32_t el_mask = 0xc;

}  // namespace

unsigned SystemState::StackBank() const {
    return status & 1;
}

std::uint32_t SystemState::Pstate(const Jit& jit) const {
    return status | (jit.GetPstate() & nzcv);
}

bool SystemState::SetPstate(Jit& jit, std::uint32_t pstate) {
    const auto mode = pstate & mode_mask;
    if ((mode != 0 && mode != 4 && mode != 5) || (pstate & ~(daif | nzcv | pan | mode_mask))) {
        return false;
    }
    const auto old_bank = StackBank();
    status = pstate & ~nzcv;
    if (old_bank != StackBank()) {
        stack[old_bank] = jit.GetSP();
        jit.SetSP(stack[StackBank()]);
    }
    jit.SetPstate(pstate & nzcv);
    return true;
}

std::optional<std::uint64_t> SystemState::Read(const Jit& jit, std::uint16_t encoding) const {
    switch (encoding) {
    case 0xc200: return spsr_el1;
    case 0xc201: return elr_el1;
    case 0xc208: return StackBank() == 0 ? jit.GetSP() : stack[0];
    case 0xc210: return StackBank();              // SPSel
    case 0xc212: return status & el_mask;         // CurrentEL
    case 0xc290: return esr_el1;
    case 0xc300: return far_el1;
    case 0xc600: return vbar_el1;
    case 0xda11: return status & daif;            // DAIF
    case 0xe208: return StackBank() == 1 ? jit.GetSP() : stack[1];
    default: return std::nullopt;
    }
}

bool SystemState::Write(Jit& jit, std::uint16_t encoding, std::uint64_t value) {
    switch (encoding) {
    case 0xc200: spsr_el1 = value; return true;
    case 0xc201: elr_el1 = value; return true;
    case 0xc208:
        if (StackBank() == 0) jit.SetSP(value);
        else stack[0] = value;
        return true;
    case 0xc210: return SetPstate(jit, (Pstate(jit) & ~1u) | (value & 1));
    case 0xc290: esr_el1 = value; return true;
    case 0xc300: far_el1 = value; return true;
    case 0xc600: vbar_el1 = value & ~UINT64_C(0x7ff); return true;
    case 0xda11: status = (status & ~daif) | (value & daif); return true;
    case 0xe208:
        if (StackBank() == 1) jit.SetSP(value);
        else stack[1] = value;
        return true;
    default: return false;
    }
}

bool SystemState::ReturnFromException(Jit& jit) {
    if ((elr_el1 & 3) || (spsr_el1 >> 32) || !SetPstate(jit, static_cast<std::uint32_t>(spsr_el1))) {
        return false;
    }
    jit.ClearExclusiveState();
    jit.SetPC(elr_el1);
    return true;
}

bool SystemState::Execute(Jit& jit, std::uint32_t instruction) {
    if (!(status & el_mask)) {
        return false;
    }
    if (instruction == 0xd69f03e0) {
        return ReturnFromException(jit);
    }
    const auto immediate = (instruction >> 8) & 15;
    switch (instruction & 0xfffff0ff) {
    case 0xd50040bf: // MSR SPSel, #imm
        return immediate < 2 && Write(jit, 0xc210, immediate);
    case 0xd50340df: // MSR DAIFSet, #imm
        status |= immediate << 6;
        return true;
    case 0xd50340ff: // MSR DAIFClr, #imm
        status &= ~(immediate << 6);
        return true;
    default:
        break;
    }
    if ((instruction & 0xffd00000) != 0xd5100000) {
        return false;
    }
    const std::uint16_t encoding = (instruction >> 5) & 0xffff;
    const auto rt = instruction & 31;
    // SP_EL1 is available for host exception entry and state transfer.
    if (encoding == 0xe208 || (encoding == 0xc208 && StackBank() == 0)) {
        return false;
    }
    if (instruction & (1 << 21)) {
        const auto result = Read(jit, encoding);
        if (!result) return false;
        if (rt != 31) jit.SetRegister(rt, *result);
        return true;
    }
    return Write(jit, encoding, rt == 31 ? 0 : jit.GetRegister(rt));
}

}  // namespace Dynarmic::A64
