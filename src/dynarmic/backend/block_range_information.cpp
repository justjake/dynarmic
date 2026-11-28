/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/block_range_information.h"

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location) {
    if (boost::icl::is_empty(range)) return;
    const auto first = boost::icl::first(range);
    const auto last = boost::icl::last(range);
    for (auto page = first >> page_shift; page <= (last >> page_shift); ++page) {
        pages[page].push_back({first, last, location});
    }
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::ClearCache() {
    pages.clear();
}

template<typename ProgramCounterType>
tsl::robin_set<IR::LocationDescriptor> BlockRangeInformation<ProgramCounterType>::InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges) {
    tsl::robin_set<IR::LocationDescriptor> erase_locations;
    for (auto invalidate_interval : ranges) {
        const auto first = boost::icl::first(invalidate_interval);
        const auto last = boost::icl::last(invalidate_interval);
        const auto last_page = last >> page_shift;
        for (auto page = pages.lower_bound(first >> page_shift);
             page != pages.end() && page->first <= last_page; ++page) {
            for (const auto& block : page->second) {
                if (block.first <= last && block.last >= first) {
                    erase_locations.insert(block.location);
                }
            }
        }
    }
    // TODO: EFFICIENCY: Remove ranges that are to be erased.
    return erase_locations;
}

template class BlockRangeInformation<u32>;
template class BlockRangeInformation<u64>;

}  // namespace Dynarmic::Backend
