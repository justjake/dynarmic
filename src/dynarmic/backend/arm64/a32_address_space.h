/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf);

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void ClearCache() override;
    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);

protected:
    friend class A32Core;

    void EmitPrelude();
    EmitConfig GetEmitConfig() override;
    void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) override;

    const A32::UserConfig conf;
    BlockRangeInformation<u32> block_ranges;

    struct DispatchEntry {
        u64 descriptor = 0;
        CodePtr entry = nullptr;
    };
    static constexpr size_t dispatch_index_bits = 15;
    static constexpr size_t dispatch_entries = size_t{1} << dispatch_index_bits;
    std::array<DispatchEntry, dispatch_entries> dispatch_cache{};
    CodePtr LookupForDispatch(IR::LocationDescriptor descriptor);

};

}  // namespace Dynarmic::Backend::Arm64
