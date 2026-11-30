/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/emit_arm64.h"

#include <oaknut/oaknut.hpp>
#include <bit>

extern "C" void fujimod_dynarmic_guard_transfer(std::uint64_t ctx, std::uint64_t word, std::uint64_t base);

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

template<>
void EmitIR<IR::Opcode::Void>(oaknut::CodeGenerator&, EmitContext&, IR::Inst*) {}

template<>
void EmitIR<IR::Opcode::Identity>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

template<>
void EmitIR<IR::Opcode::Breakpoint>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.BRK(0);
}

struct GuardSpan {
    s32 offset;
    u32 length;
    bool write;
};

static std::optional<GuardSpan> DecodeGuardSpan(u32 word) {
    const auto major = (word >> 25) & 7;
    const bool pre = (word & (1 << 24)) != 0;
    const bool up = (word & (1 << 23)) != 0;
    const bool data = (word & (1 << 22)) != 0;
    const bool load = (word & (1 << 20)) != 0;
    if (major == 4) {
        const auto length = 4 * std::popcount(word & 0xffffu);
        return GuardSpan{up ? 4 * pre : -length + 4 * !pre, static_cast<u32>(length), !load};
    }
    const bool extra = major <= 1;
    const bool double_word = extra && (word & 0x0e1000d0) == 0x000000d0;
    const auto length = extra ? (double_word ? 8u : (word & 0x60) == 0x40 ? 1u : 2u) : data ? 1u : 4u;
    const bool writes = !load && !(extra && (word & 0x0e1000f0) == 0x000000d0);
    if (!pre) {
        return GuardSpan{0, length, writes};
    }
    if (extra ? !data : (word & (1 << 25)) != 0) {
        return std::nullopt;
    }
    const s32 offset = extra ? ((word >> 4) & 0xf0) | (word & 15) : word & 4095;
    return GuardSpan{up ? offset : -offset, length, writes};
}

template<>
void EmitIR<IR::Opcode::CallHostFunction>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const u64 function = args[0].GetImmediateU64();
    const auto inline_guard = function == reinterpret_cast<std::uintptr_t>(&fujimod_dynarmic_guard_transfer)
        ? DecodeGuardSpan(static_cast<u32>(args[2].GetImmediateU64())) : std::nullopt;
    ctx.reg_alloc.PrepareForCall(args[1], args[2], args[3]);
    oaknut::Label slow, done;
    if (inline_guard) {
        const auto offset = inline_guard->offset;
        if (offset >= 0) {
            code.ADD(Wscratch1, W2, static_cast<u32>(offset));
        } else {
            code.SUB(Wscratch1, W2, static_cast<u32>(-offset));
        }
        code.UBFX(Xscratch0, Xscratch1, 12, 20);
        code.LDR(Xscratch0, Xpagetable, Xscratch0, LSL, 3);
        code.CBZ(Xscratch0, slow);
        if (inline_guard->write) {
            code.TBNZ(Xscratch0, 0, slow);
            if (ctx.conf.state_observe_stores_offset != 0) {
                code.LDRB(Wscratch0, Xstate, ctx.conf.state_observe_stores_offset);
                code.CBNZ(Wscratch0, slow);
                code.LDR(Xscratch0, Xstate, ctx.conf.state_store_guard_offset);
                code.LDRB(Wscratch0, Xscratch0);
                code.CBNZ(Wscratch0, slow);
            }
        }
        code.AND(Wscratch1, Wscratch1, 4095);
        code.CMP(Wscratch1, 4096 - inline_guard->length);
        code.B(LS, done);
        code.l(slow);
    }
    code.MOV(Xscratch0, function);
    code.BLR(Xscratch0);
    code.l(done);
}

template<>
void EmitIR<IR::Opcode::LoadHostU32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto value = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(value);
    code.MOV(Xscratch0, args[0].GetImmediateU64());
    code.LDR(*value, Xscratch0);
}

template<>
void EmitIR<IR::Opcode::PushRSB>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const IR::LocationDescriptor target{args[0].GetImmediateU64()};

    code.LDR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Wscratch2, Wscratch2, sizeof(RSBEntry));
    code.AND(Wscratch2, Wscratch2, RSBIndexMask);
    code.STR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Xscratch2, SP, Xscratch2);

    code.MOV(Xscratch0, target.Value());
    EmitBlockLinkRelocation(code, ctx, target, BlockRelocationType::MoveToScratch1);
    code.STP(Xscratch0, Xscratch1, Xscratch2, offsetof(StackLayout, rsb));
}

template<>
void EmitIR<IR::Opcode::GetCarryFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetOverflowFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetGEFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetNZCVFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZCVFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetNZFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, *Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, *Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetUpperFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetLowerFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetCFlagFromNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    auto Wc = ctx.reg_alloc.WriteW(inst);
    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wc, Wnzcv);

    code.AND(Wc, Wnzcv, 1 << 29);
}

template<>
void EmitIR<IR::Opcode::NZCVFromPackedFlags>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

static void EmitAddCycles(oaknut::CodeGenerator& code, EmitContext& ctx, size_t cycles_to_add) {
    if (!ctx.conf.enable_cycle_counting) {
        return;
    }
    if (cycles_to_add == 0) {
        return;
    }

    if (oaknut::AddSubImm::is_valid(cycles_to_add)) {
        code.SUB(Xticks, Xticks, cycles_to_add);
    } else {
        code.MOV(Xscratch1, cycles_to_add);
        code.SUB(Xticks, Xticks, Xscratch1);
    }
}

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block block, const EmitConfig& conf, FastmemManager& fastmem_manager) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }

    EmittedBlockInfo ebi;

    FpsrManager fpsr_manager{code, conf.state_fpsr_offset};
    RegAlloc reg_alloc{code, fpsr_manager, GPR_ORDER, FPR_ORDER, block.size()};
    EmitContext ctx{block, reg_alloc, conf, ebi, fpsr_manager, fastmem_manager, {}};

    ebi.entry_point = code.xptr<CodePtr>();

    const auto location = block.Location();
    const bool single_step = conf.guest_a64 ? A64::LocationDescriptor{location}.SingleStepping()
                                            : A32::LocationDescriptor{location}.SingleStepping();
    const bool supports_local = conf.guest_a64 && conf.check_halt_at_block_entry
                             && conf.enable_cycle_counting && !conf.fastmem_pointer && !single_step;
    if (supports_local && block.GetCondition() == IR::Cond::AL) {
        ebi.local_instructions = block.CycleCount();
        for (const auto& inst : block) {
            const auto op = inst.GetOpcode();
            const bool local_state = inst.WritesToCoreRegister() || inst.WritesToCPSR()
                                  || inst.WritesToFPCR() || inst.WritesToFPSR()
                                  || inst.IsSetCheckBitOperation() || op == IR::Opcode::PushRSB;
            if (inst.IsMemoryReadOrWrite() || op == IR::Opcode::A64GetCNTPCT
                || op == IR::Opcode::LoadHostU32 || op == IR::Opcode::Breakpoint
                || (inst.MayHaveSideEffects() && !local_state)) {
                ebi.local_instructions = 0;
                break;
            }
        }
    }

    // Reject linked nonlocal targets before they can retire any instructions.
    const bool check_local = supports_local && ebi.local_instructions == 0;
    const auto check_entry = [&](u64 cost, bool local_guard) {
        const bool budget = conf.enable_cycle_counting && !single_step && cost != 0;
        const bool halt = conf.check_halt_at_block_entry && !single_step;
        if (!budget && !halt && !local_guard) return;
        oaknut::Label refused, fits;
        if (local_guard) {
            code.CBNZ(Xfastmem.toW(), refused);
        }
        if (budget) {
            code.CMP(Xticks, cost);
            if (halt) code.B(LT, refused);
            else code.B(GE, fits);
        }
        if (halt) {
            code.LDAR(Wscratch0, Xhalt);
            code.CBZ(Wscratch0, fits);
        }
        code.l(refused);
        if (conf.guest_a64) {
            code.MOV(Xscratch0, A64::LocationDescriptor{location}.PC());
            code.STR(Xscratch0, Xstate, offsetof(A64JitState, pc));
        } else {
            code.MOV(Wscratch0, A32::LocationDescriptor{location}.PC());
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * 15);
        }
        EmitRelocation(code, ctx, LinkTarget::ReturnFromRunCode);
        code.l(fits);
    };
    if (ctx.block.GetCondition() == IR::Cond::AL) {
        ASSERT(!ctx.block.HasConditionFailedLocation());
    } else {
        ASSERT(ctx.block.HasConditionFailedLocation());
        oaknut::Label pass;

        pass = conf.emit_cond(code, ctx, ctx.block.GetCondition());
        check_entry(ctx.block.ConditionFailedCycleCount(), check_local);
        EmitAddCycles(code, ctx, ctx.block.ConditionFailedCycleCount());
        conf.emit_condition_failed_terminal(code, ctx);

        code.l(pass);
    }

    check_entry(block.CycleCount(), check_local);
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;

        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)                    \
    case IR::Opcode::name:                         \
        EmitIR<IR::Opcode::name>(code, ctx, inst); \
        break;
#define A32OPC(name, type, ...)                         \
    case IR::Opcode::A32##name:                         \
        EmitIR<IR::Opcode::A32##name>(code, ctx, inst); \
        break;
#define A64OPC(name, type, ...)                         \
    case IR::Opcode::A64##name:                         \
        EmitIR<IR::Opcode::A64##name>(code, ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            ASSERT_FALSE("Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        reg_alloc.UpdateAllUses();
        reg_alloc.AssertAllUnlocked();

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(code, ctx);
        }
    }

    fpsr_manager.Spill();

    reg_alloc.AssertNoMoreUses();

    EmitAddCycles(code, ctx, block.CycleCount());
    conf.emit_terminal(code, ctx);
    code.BRK(0);

    for (const auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    code.BRK(0);

    ebi.size = code.xptr<CodePtr>() - ebi.entry_point;
    return ebi;
}

void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target) {
    ctx.ebi.relocations.emplace_back(Relocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, link_target});
    code.NOP();
}

void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type) {
    ctx.ebi.block_relocations[descriptor].emplace_back(BlockRelocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, type});
    switch (type) {
    case BlockRelocationType::Branch:
        code.NOP();
        break;
    case BlockRelocationType::MoveToScratch1:
        code.BRK(0);
        code.NOP();
        break;
    default:
        UNREACHABLE();
    }
}

}  // namespace Dynarmic::Backend::Arm64
