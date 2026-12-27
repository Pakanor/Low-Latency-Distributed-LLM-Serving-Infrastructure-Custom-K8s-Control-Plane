#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "page_allocator.hpp"

namespace py = pybind11;

PYBIND11_MODULE(llm_allocator_cpp, m) {
    m.doc() = "C++ High-Performance DRAM Page Allocator for KV-Cache with Swapping";

    py::class_<llm_infra::PageAllocator>(m, "PageAllocator")
        .def(py::init<size_t, size_t, size_t, size_t>(),
             py::arg("total_blocks"),
             py::arg("tokens_per_block"),
             py::arg("bytes_per_token"),
             py::arg("total_cpu_blocks") = 32)
        .def("allocate_block", &llm_infra::PageAllocator::allocate_block, py::call_guard<py::gil_scoped_release>())
        .def("allocate_blocks", &llm_infra::PageAllocator::allocate_blocks, py::arg("count"), py::call_guard<py::gil_scoped_release>())
        .def("share_block", &llm_infra::PageAllocator::share_block, py::arg("block_id"), py::call_guard<py::gil_scoped_release>())
        .def("free_block", &llm_infra::PageAllocator::free_block, py::arg("block_id"), py::call_guard<py::gil_scoped_release>())
        .def("swap_out", &llm_infra::PageAllocator::swap_out, py::arg("gpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("swap_in", &llm_infra::PageAllocator::swap_in, py::arg("cpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("get_cpu_block_id", &llm_infra::PageAllocator::get_cpu_block_id, py::arg("gpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("release_swapped_block", &llm_infra::PageAllocator::release_swapped_block, py::arg("cpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("get_host_ptr", &llm_infra::PageAllocator::get_host_ptr, py::arg("cpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("get_device_ptr", &llm_infra::PageAllocator::get_device_ptr, py::arg("gpu_block_id"), py::call_guard<py::gil_scoped_release>())
        .def("is_zero_copy", &llm_infra::PageAllocator::is_zero_copy)
        .def("get_block_size", &llm_infra::PageAllocator::get_block_size)
        .def("get_bytes_per_token", &llm_infra::PageAllocator::get_bytes_per_token)
        .def("get_host_pool_bytes", &llm_infra::PageAllocator::get_host_pool_bytes)
        .def("get_num_free_blocks", &llm_infra::PageAllocator::get_num_free_blocks, py::call_guard<py::gil_scoped_release>())
        .def("get_num_free_cpu_blocks", &llm_infra::PageAllocator::get_num_free_cpu_blocks, py::call_guard<py::gil_scoped_release>())
        .def("get_total_blocks", &llm_infra::PageAllocator::get_total_blocks)
        .def("get_utilization_percentage", &llm_infra::PageAllocator::get_utilization_percentage, py::call_guard<py::gil_scoped_release>());

    // A table is not thread-safe, so its methods keep the GIL, which serialises them.
    // They may wait for the allocator mutex, but that cannot deadlock: whoever holds
    // the mutex never needs the GIL before releasing it.
    py::class_<llm_infra::SequenceBlockTable>(m, "SequenceBlockTable")
        .def(py::init<llm_infra::PageAllocator&>(), py::arg("allocator"), py::keep_alive<1, 2>())
        .def("append_token", &llm_infra::SequenceBlockTable::append_token)
        .def("append_block", &llm_infra::SequenceBlockTable::append_block, py::arg("block_id"))
        .def("release", &llm_infra::SequenceBlockTable::release)
        .def("replace_block", &llm_infra::SequenceBlockTable::replace_block,
             py::arg("old_block_id"), py::arg("new_block_id"))
        .def("get_physical_blocks", &llm_infra::SequenceBlockTable::get_physical_blocks)
        .def("get_tokens_count", &llm_infra::SequenceBlockTable::get_tokens_count);
}