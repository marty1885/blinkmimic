// A producer writes each activation tile into the destination core's L1 inbox.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {
constexpr uint32_t bytes = 2048, first_inner = 16, hidden = 8, bands = 4;
constexpr uint32_t input = 0, weight = 1, bias = 2, inbox = 5, output = 16;

volatile uint32_t* signal(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}
}

void kernel_main() {
#if defined(WEIGHT_CACHE)
    DeviceZoneScopedN("decoder-weight-placement");
    constexpr uint32_t inner = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr auto layout = TensorAccessorArgs<2>();
    const auto source = TensorAccessor(layout, get_arg_val<uint32_t>(0), bytes);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const uint32_t target = get_write_ptr(weight);
    for (uint32_t k = 0; k < inner; ++k) {
        noc_async_read_page(k * width + column, source, target + k * bytes);
    }
    noc_async_read_barrier();
#elif defined(FIRST_WRITER)
    constexpr bool save = get_compile_time_arg_val(0);
    constexpr auto tape_layout = TensorAccessorArgs<1>();
    const uint32_t band = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const auto tape = TensorAccessor(tape_layout, get_arg_val<uint32_t>(2), bytes);
    // The globally allocated CB spans both groups and has the same L1
    // address on every participating worker.
    const uint32_t remote_inbox = get_write_ptr(inbox);
    for (uint32_t m = 0; m < bands; ++m) {
        const uint32_t x = get_arg_val<uint32_t>(3 + 3 * m);
        const uint32_t y = get_arg_val<uint32_t>(4 + 3 * m);
        const uint32_t slot = get_arg_val<uint32_t>(5 + 3 * m);
        {
            DeviceZoneScopedN("decoder-route-input-wait");
            cb_wait_front(output, 1);
        }
        DeviceZoneScopedN("decoder-route-write");
        const uint32_t source = get_read_ptr(output);
        noc_async_write(source, get_noc_addr(x, y, remote_inbox + (slot * hidden + column) * bytes), bytes);
        if constexpr (save) {
            noc_async_write_page((band + m) * hidden + column, tape, source);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(slot)), 1);
        cb_pop_front(output, 1);
    }
    noc_async_atomic_barrier();
#elif defined(FINAL_WRITER)
    constexpr auto layout = TensorAccessorArgs<0>();
    const auto dest = TensorAccessor(layout, get_arg_val<uint32_t>(0), bytes);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(output, 1);
        noc_async_write_page(get_arg_val<uint32_t>(2 + i), dest, get_read_ptr(output));
        noc_async_write_barrier();
        cb_pop_front(output, 1);
    }
#elif defined(FIRST_READER)
    constexpr bool multicast = get_compile_time_arg_val(0);
    constexpr bool cached = get_compile_time_arg_val(1);
    constexpr bool streamed = get_compile_time_arg_val(2);
    constexpr bool prefetched = get_compile_time_arg_val(3);
    constexpr auto x_layout = TensorAccessorArgs<4>();
    constexpr auto w_layout = TensorAccessorArgs<x_layout.next_compile_time_args_offset()>();
    constexpr auto b_layout = TensorAccessorArgs<w_layout.next_compile_time_args_offset()>();
    const uint32_t band = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_layout, get_arg_val<uint32_t>(2), bytes);
    const auto w = TensorAccessor(w_layout, get_arg_val<uint32_t>(3), bytes);
    const auto b = TensorAccessor(b_layout, get_arg_val<uint32_t>(4), bytes);
    cb_reserve_back(weight, first_inner);
    cb_reserve_back(bias, 1);
    const uint32_t w_ptr = get_write_ptr(weight);
    if constexpr (!cached) {
        for (uint32_t k = 0; k < first_inner; ++k) {
            noc_async_read_page(k * hidden + column, w, w_ptr + k * bytes);
        }
    }
    noc_async_read_page(column, b, get_write_ptr(bias));
    noc_async_read_barrier();
    cb_push_back(weight, first_inner);
    cb_push_back(bias, 1);

    constexpr uint32_t panels = streamed ? bands : 1;
    constexpr uint32_t panel_tiles = bands * first_inner / panels;
    const uint32_t segments = get_arg_val<uint32_t>(5);
    const auto load_panel = [&](uint32_t panel, uint32_t target) {
        for (uint32_t tile = 0; tile < panel_tiles; ++tile) {
            noc_async_read_page(band * first_inner + panel * panel_tiles + tile, x, target + tile * bytes);
        }
    };
    if constexpr (prefetched) {
        if (column == 0) {
            cb_reserve_back(input, panel_tiles);
            load_panel(0, get_write_ptr(input));
        }
    }
    for (uint32_t panel = 0; panel < panels; ++panel) {
        cb_reserve_back(input, panel_tiles);
        const uint32_t x_ptr = get_write_ptr(input);
        const uint32_t ready = 2 + panel;
        if (!multicast || column == 0) {
            DeviceZoneScopedN("decoder-input-dram");
            if constexpr (!prefetched) {
                load_panel(panel, x_ptr);
            }
            noc_async_read_barrier();
        }
        if constexpr (prefetched) {
            if (column == 0 && panel + 1 < panels) {
                // The next panel has a disjoint slot in this invocation's
                // fixed L1 input buffer. Start the read before multicasting
                // the current panel. The next iteration joins the read.
                load_panel(panel + 1, x_ptr + panel_tiles * bytes);
            }
        }
        if constexpr (multicast) {
            if (column == 0) {
                DeviceZoneScopedN("decoder-input-multicast");
                constexpr uint32_t packet = bytes * 4;
                for (uint32_t segment = 0; segment < segments; ++segment) {
                    const uint32_t x0 = get_arg_val<uint32_t>(6 + 3 * segment);
                    const uint32_t x1 = get_arg_val<uint32_t>(7 + 3 * segment);
                    const uint32_t y = get_arg_val<uint32_t>(8 + 3 * segment);
                    for (uint32_t offset = 0; offset < panel_tiles * bytes; offset += packet) {
                        if (x0 == x1) {
                            noc_async_write(x_ptr + offset, get_noc_addr(x0, y, x_ptr + offset), packet);
                        } else {
                            noc_async_write_multicast(x_ptr + offset,
                                                      get_noc_multicast_addr(x0, y, x1, y, x_ptr + offset),
                                                      packet, x1 - x0 + 1);
                        }
                    }
                }
                noc_async_write_barrier();
                noc_semaphore_set(signal(ready), 1);
                for (uint32_t segment = 0; segment < segments; ++segment) {
                    const uint32_t x0 = get_arg_val<uint32_t>(6 + 3 * segment);
                    const uint32_t x1 = get_arg_val<uint32_t>(7 + 3 * segment);
                    const uint32_t y = get_arg_val<uint32_t>(8 + 3 * segment);
                    if (x0 == x1) {
                        noc_semaphore_inc(get_noc_addr(x0, y, get_semaphore(ready)), 1);
                    } else {
                        noc_semaphore_set_multicast(get_semaphore(ready),
                                                    get_noc_multicast_addr(x0, y, x1, y, get_semaphore(ready)),
                                                    x1 - x0 + 1);
                    }
                }
                noc_async_write_barrier();
                noc_async_atomic_barrier();
            } else {
                noc_semaphore_wait(signal(ready), 1);
                noc_semaphore_set(signal(ready), 0);
            }
        }
        cb_push_back(input, panel_tiles);
    }
#else
    constexpr bool cached = get_compile_time_arg_val(0);
    constexpr auto w_layout = TensorAccessorArgs<1>();
    constexpr auto b_layout = TensorAccessorArgs<w_layout.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(w_layout, get_arg_val<uint32_t>(0), bytes);
    const auto b = TensorAccessor(b_layout, get_arg_val<uint32_t>(1), bytes);
    const uint32_t count = get_arg_val<uint32_t>(2);
    cb_reserve_back(weight, hidden);
    cb_reserve_back(bias, 1);
    const uint32_t local = get_write_ptr(weight);
    if constexpr (!cached) {
        for (uint32_t k = 0; k < hidden; ++k) {
            noc_async_read_page(k, w, local + k * bytes);
        }
    }
    noc_async_read_page(0, b, get_write_ptr(bias));
    noc_async_read_barrier();
    cb_push_back(weight, hidden);
    cb_push_back(bias, 1);
    for (uint32_t i = 0; i < count; ++i) {
        cb_reserve_back(inbox, hidden);
        noc_semaphore_wait(signal(i), hidden);
        noc_semaphore_set(signal(i), 0);
        cb_push_back(inbox, hidden);
    }
#endif
}
