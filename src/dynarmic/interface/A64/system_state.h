/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace Dynarmic::A64 {

class Jit;

/// Banked state for an embedder providing AArch64 EL0 and EL1.
/// The embedder owns translation, device routing and exception delivery. It
/// must invalidate its translation view whenever those controls change.
class SystemState final {
public:
    std::uint32_t Pstate(const Jit& jit) const;
    bool SetPstate(Jit& jit, std::uint32_t pstate);

    /// Architectural encodings use op0:op1:CRn:CRm:op2.
    std::optional<std::uint64_t> Read(const Jit& jit, std::uint16_t encoding) const;
    bool Write(Jit& jit, std::uint16_t encoding, std::uint64_t value);

    /// Apply the EL1-local state change for a delegated instruction. The
    /// system callback has already advanced PC past the instruction. Other
    /// delegated operations belong to the embedder.
    bool Execute(Jit& jit, std::uint32_t instruction);

private:
    unsigned StackBank() const;
    bool ReturnFromException(Jit& jit);

    std::uint32_t status = 0x3c5; // EL1h, DAIF masked.
    std::array<std::uint64_t, 2> stack{};
    std::uint64_t spsr_el1 = 0;
    std::uint64_t elr_el1 = 0;
    std::uint64_t esr_el1 = 0;
    std::uint64_t far_el1 = 0;
    std::uint64_t vbar_el1 = 0;
};

}  // namespace Dynarmic::A64
