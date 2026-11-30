/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/a64_translate.h"

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::A64 {
namespace {

bool IsDelegatedSystemInstruction(u32 instruction, const TranslationOptions& options) {
    if (options.coherent_el1_data_cache) {
        switch (instruction & ~31u) {
        case 0xd5087640: // DC ISW
        case 0xd5087a40: // DC CSW
        case 0xd5087e40: // DC CISW
        case 0xd50b7e20: // DC CIVAC
            return false;
        default:
            break;
        }
    }
    if ((instruction & 0xffd00000) == 0xd5100000) { // MRS/MSR (register)
        switch ((instruction >> 5) & 0xffff) {
        case 0xda10: // NZCV
        case 0xda20: // FPCR
        case 0xda21: // FPSR
        case 0xde82: // TPIDR_EL0
        case 0xde83: // TPIDRRO_EL0
            return false;
        default:
            return true;
        }
    }
    const bool exclusive = (instruction & 0x3f800000) == 0x08000000; // LDXR/STXR and pairs
    return (exclusive && !options.external_exclusive_monitor)
        || (instruction & 0xfffff0ff) == 0xd503305f             // CLREX
        || instruction == 0xd69f03e0                            // ERET
        || (instruction & 0xffd80000) == 0xd5080000             // SYS/SYSL
        || (instruction & 0xfff8f01f) == 0xd500401f;            // MSR (immediate)
}

bool IsTimingHint(u32 instruction) {
    switch (instruction) {
    case 0xd503203f: // YIELD
    case 0xd503205f: // WFE
    case 0xd503207f: // WFI
    case 0xd503209f: // SEV
    case 0xd50320bf: // SEVL
        return true;
    default:
        return false;
    }
}

}  // namespace

IR::Block Translate(LocationDescriptor descriptor, MemoryReadCodeFuncType memory_read_code, TranslationOptions options) {
    const bool single_step = descriptor.SingleStepping();

    IR::Block block{descriptor};
    TranslatorVisitor visitor{block, descriptor, options};

    bool should_continue = true;
    do {
        const u64 pc = visitor.ir.current_location->PC();

        if (const auto instruction = memory_read_code(pc)) {
            const bool system = options.hook_system_instructions && IsDelegatedSystemInstruction(*instruction, options);
            const bool hint = options.hook_system_instructions && IsTimingHint(*instruction);
            if ((system || hint) && pc != descriptor.PC()) {
                // Settle the preceding guest instructions before entering the
                // system callback at its own tick.
                visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
                break;
            }
            if (system) {
                should_continue = visitor.RaiseException(Exception::SystemInstruction, *instruction);
            } else if (auto decoder = Decode<TranslatorVisitor>(*instruction)) {
                should_continue = decoder->get().call(visitor, *instruction);
            } else {
                should_continue = visitor.InterpretThisInstruction();
            }
        } else {
            should_continue = visitor.RaiseException(Exception::NoExecuteFault);
        }

        visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
        block.CycleCount()++;
    } while (should_continue && !single_step);

    if (single_step && should_continue) {
        visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
    }

    ASSERT_MSG(block.HasTerminal(), "Terminal has not been set");

    block.SetEndLocation(*visitor.ir.current_location);

    return block;
}

bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction) {
    TranslatorVisitor visitor{block, descriptor, {}};

    bool should_continue = true;
    if (auto decoder = Decode<TranslatorVisitor>(instruction)) {
        should_continue = decoder->get().call(visitor, instruction);
    } else {
        should_continue = visitor.InterpretThisInstruction();
    }

    visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
    block.CycleCount()++;

    block.SetEndLocation(*visitor.ir.current_location);

    return should_continue;
}

}  // namespace Dynarmic::A64
