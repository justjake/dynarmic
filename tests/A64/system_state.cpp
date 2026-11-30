/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/system_state.h"

namespace {

using namespace Dynarmic::A64;

struct SystemEnv final : A64TestEnv {
    Jit* jit = nullptr;
    SystemState state;
    std::vector<std::pair<u64, u64>> entries;
    std::optional<u64> wait;
    bool unexpected = false;

    void ExceptionRaised(u64 pc, Exception exception) override {
        if (exception == Exception::SystemInstruction) {
            entries.emplace_back(pc, ticks_left);
            if (jit->GetPC() != pc + 4 || !state.Execute(*jit, MemoryReadCode(pc).value())) {
                unexpected = true;
                jit->HaltExecution(Dynarmic::HaltReason::UserDefined2);
            }
        } else if (exception == Exception::WaitForInterrupt) {
            wait = pc;
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
        } else {
            unexpected = true;
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined2);
        }
    }
};

TEST_CASE("A64 system callbacks start at their own instruction boundary", "[a64][system]") {
    SystemEnv env;
    UserConfig config{&env};
    config.hook_system_instructions = true;
    config.hook_hint_instructions = true;
    Jit jit{config};
    env.jit = &jit;
    env.code_mem = {
        0x91000400, // ADD X0, X0, #1
        0xd50341ff, // MSR DAIFClr, #1
        0xd53b4221, // MRS X1, DAIF
        0xd503207f, // WFI
        0x91000400, // ADD X0, X0, #1
    };

    env.ticks_left = 1;
    jit.Run();
    REQUIRE(jit.GetPC() == 4);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.entries.empty());

    env.ticks_left = 2;
    jit.Run();
    REQUIRE(jit.GetPC() == 12);
    REQUIRE(jit.GetRegister(1) == 0x380);
    REQUIRE(env.entries.size() == 2);
    REQUIRE(env.entries[0].first == 4);
    REQUIRE(env.entries[1].first == 8);
#ifdef __aarch64__
    REQUIRE(env.entries[0].second == 2);
    REQUIRE(env.entries[1].second == 1);
#endif

    env.ticks_left = 3;
    jit.Run();
    REQUIRE(env.wait == 12);
    REQUIRE(jit.GetPC() == 16);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE_FALSE(env.unexpected);
}

TEST_CASE("A64 ERET restores banked stack and exception state", "[a64][system]") {
    SystemEnv env;
    UserConfig config{&env};
    config.hook_system_instructions = true;
    Jit jit{config};
    env.jit = &jit;
    env.code_mem = {0xd69f03e0}; // ERET

    REQUIRE(env.state.Write(jit, 0xc208, 0x1000)); // SP_EL0
    REQUIRE(env.state.Write(jit, 0xe208, 0x2000)); // SP_EL1
    REQUIRE(env.state.Write(jit, 0xc200, 0x60000384)); // SPSR_EL1
    REQUIRE(env.state.Write(jit, 0xc201, 0x4000)); // ELR_EL1
    REQUIRE(jit.GetSP() == 0x2000);
    env.ticks_left = 1;
    jit.Run();
    REQUIRE_FALSE(env.unexpected);
    REQUIRE(jit.GetPC() == 0x4000);
    REQUIRE(jit.GetSP() == 0x1000);
    REQUIRE(env.state.Pstate(jit) == 0x60000384);
    REQUIRE(env.state.Read(jit, 0xe208) == 0x2000);
    REQUIRE_FALSE(env.state.SetPstate(jit, 9)); // EL2h is outside this model.
    REQUIRE(env.state.Pstate(jit) == 0x60000384);
}

#ifdef __aarch64__
TEST_CASE("A64 callback abort preserves the fault PC and retires the prefix", "[a64][system]") {
    struct FaultEnv final : A64TestEnv {
        Jit* jit = nullptr;
        std::optional<MemoryAccessPosition> position;
        u64 MemoryRead64(u64) override {
            abort_access();
            return ~u64(0);
        }
        void MemoryWrite64(u64, u64) override {
            abort_access();
        }
        void abort_access() {
            position = jit->GetMemoryAccessPosition();
            jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
        }
    } env;
    const bool load = GENERATE(false, true);
    UserConfig config{&env};
    config.check_halt_on_memory_access = true;
    config.track_memory_access = true;
    Jit jit{config};
    env.jit = &jit;
    env.code_mem_start_address = 0x100003000;
    env.code_mem = {
        0x91000400, // ADD X0, X0, #1
        load ? 0xf9400020u : 0xf9000020u, // LDR/STR X0, [X1]
        0x91000400, // ADD X0, X0, #1
        0x14000000, // B .
    };
    jit.SetPC(env.code_mem_start_address);
    jit.SetRegister(1, 0x5000);
    env.ticks_left = 4;
    REQUIRE(Has(jit.Run(), Dynarmic::HaltReason::MemoryAbort));
    REQUIRE(env.position.has_value());
    REQUIRE(env.position->pc == env.code_mem_start_address + 4);
    REQUIRE(env.position->ticks_remaining == 3);
    REQUIRE(jit.GetPC() == env.code_mem_start_address + 4);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.ticks_left == 3);
    REQUIRE(env.modified_memory.empty());
}

TEST_CASE("A64 pause at linked block preserves the excluded store", "[a64][system]") {
    struct PauseEnv final : A64TestEnv {
        Jit* jit = nullptr;
        bool pause = false;
        u64 MemoryRead64(u64) override {
            if (pause) jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
            return 0x62;
        }
    } env;
    UserConfig config{&env};
    config.hook_system_instructions = true;
    Jit jit{config};
    env.jit = &jit;
    env.code_mem = {
        0xf9400020, // LDR X0, [X1]
        0x14000001, // B to the store block
        0xf9000040, // STR X0, [X2]
        0x14000000, // B .
    };
    jit.SetRegister(1, 0x5000);
    jit.SetRegister(2, 0x6000);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(env.A64TestEnv::MemoryRead64(0x6000) == 0x62);
    env.modified_memory.clear();
    env.pause = true;
    jit.SetPC(0);
    env.ticks_left = 4;
    REQUIRE(Has(jit.Run(), Dynarmic::HaltReason::UserDefined1));
    REQUIRE(jit.GetPC() == 8);
    REQUIRE(env.ticks_left == 2);
    REQUIRE(env.modified_memory.empty());

    env.pause = false;
    jit.Run();
    REQUIRE(env.A64TestEnv::MemoryRead64(0x6000) == 0x62);
}

TEST_CASE("A64 exhausted block budget restores the full PC without a store", "[a64][system]") {
    A64TestEnv env;
    Jit jit{UserConfig{&env}};
    env.code_mem_start_address = 0x100001000;
    env.code_mem = {
        0x91000400, // ADD X0, X0, #1
        0xf9000020, // STR X0, [X1]
        0x14000000, // B .
    };
    jit.SetPC(env.code_mem_start_address);
    jit.SetRegister(1, 0x8000);
    jit.SetRegister(7, 0x123456789abcdef0);
    env.ticks_left = 1;
    jit.Run();
    REQUIRE(jit.GetPC() == env.code_mem_start_address);
    REQUIRE(jit.GetRegister(0) == 0);
    REQUIRE(jit.GetRegister(7) == 0x123456789abcdef0);
    REQUIRE(env.ticks_left == 1);
    REQUIRE(env.modified_memory.empty());

    jit.Step();
    REQUIRE(jit.GetPC() == env.code_mem_start_address + 4);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.modified_memory.empty());
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(jit.GetPC() == env.code_mem_start_address + 8);
    REQUIRE(env.MemoryRead64(0x8000) == 1);
}
#endif

}  // namespace
