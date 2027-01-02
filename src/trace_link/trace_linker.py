import bisect
import gzip
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

from hta.analyzers.critical_path_analysis import CPEdgeType
from hta.trace_analysis import TraceAnalysis

from ..host_trace.errors import HostTraceError
from ..host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from ..host_trace.node import HostNode
from ..host_trace.reader import named_gz
from ..host_trace.trace import HostTrace
from .chakra_device_trace_loader import ChakraDeviceTraceLoader
from .kineto_operator import KinetoOperator
from .progress import progress
from .unique_id_assigner import UniqueIdAssigner


def _start(op: KinetoOperator) -> int:
    return op.timestamp


def _end(op: KinetoOperator) -> int:
    return op.timestamp + op.inclusive_dur


class TraceLinker:
    """
    Links Chakra host execution traces (ET) and Chakra device ET to generate Chakra host + device ET.

    Attributes
        chakra_device_trace_loader (ChakraDeviceTraceLoader): Loader for Chakra device execution traces.
        id_assigner (UniqueIdAssigner): Assigns unique IDs to operators.
    """

    def __init__(self) -> None:
        """Initialize the TraceLinker with a log level."""
        self.chakra_device_trace_loader = ChakraDeviceTraceLoader()
        self.id_assigner = UniqueIdAssigner()

    def link(self, rank: int, chakra_host_trace: str, chakra_device_trace: str, output_file: str) -> None:
        """
        Links Chakra host execution traces (ET) and Chakra device ET to generate Chakra host + device ET.

        Args:
            rank (int): Rank for the input traces.
            chakra_host_trace (str): Path to the Chakra host execution trace file.
            chakra_device_trace (str): Path to the Kineto trace file.
            output_file (str): Path for the output nyTorch execution trace plus file.
        """
        logging.info("Loading the host trace.")
        host_trace = HostTrace.from_file(chakra_host_trace)
        host_ops = self.collect_host_ops(host_trace)

        logging.info("Loading the device trace.")
        (
            kineto_cpu_ops,
            kineto_tid_ops_map,
            kineto_tid_cpu_ops_map,
            kineto_correlation_cuda_runtime_map,
            kineto_gpu_ops,
            kineto_id_arrow_op_map,
            kineto_id_cuda_launch_op_map,
            kineto_process_start_time,
            kineto_process_end_time,
            kineto_thread_debug,
            kineto_rf_id_to_device_op_map,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
            kineto_external_id_to_kineto_op_map,
        ) = self.chakra_device_trace_loader.load(chakra_device_trace)

        logging.info("Enforcing inter-thread order. This is slow on a large trace.")
        kineto_tid_cpu_ops_map = self.enforce_inter_thread_order(kineto_tid_cpu_ops_map)

        logging.info("Running the critical path analysis. This is slow on a large trace.")
        sync_deps = self.load_sync_dependencies(rank, chakra_device_trace)
        self.enforce_sync_dep(
            kineto_external_id_to_kineto_op_map,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
            kineto_tid_ops_map,
            sync_deps,
        )
        self.enforce_stream_wait_dep(kineto_gpu_ops, kineto_tid_ops_map)
        host_rf_ids = {op.rf_id for op in host_ops if op.rf_id is not None}
        self.enforce_blocking_call_dep(kineto_tid_ops_map, kineto_gpu_ops, host_rf_ids)

        chakra_execution_trace_plus_data = self.link_traces(
            host_trace.raw,
            host_ops,
            kineto_cpu_ops,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
            kineto_correlation_cuda_runtime_map,
            kineto_rf_id_to_device_op_map,
            kineto_gpu_ops,
            kineto_thread_debug,
            kineto_process_start_time,
            kineto_process_end_time,
            kineto_external_id_to_kineto_op_map,
        )

        logging.info("Writing the output file.")
        self.dump_chakra_execution_trace_plus(chakra_execution_trace_plus_data, output_file)

    def collect_host_ops(self, trace: HostTrace[HostNode]) -> List[HostNode]:
        """
        Return the host ops to link: the process root and every node under it, sorted by id.

        These rules are the linker's, so they live here rather than in host_trace: the linker matches host ops to
        Kineto ops by rf_id, so every op needs one. Nodes that are not under the process root (orphans, and nodes in a
        parent cycle) get no Kineto data and no GPU nodes; one warning says how many there are. Their content is still
        copied into the output.

        Args:
            trace (HostTrace[HostNode]): The parsed host trace.

        Returns:
            List[HostNode]: The host ops.

        Raises:
            HostTraceError: If there is not exactly one process root, or an op has no rf_id.
        """
        root = trace.process_root()
        ops = trace.reachable_from(root)
        for op in ops:
            if op.rf_id is None:
                raise HostTraceError(
                    f"{op.where()}rf_id is missing or null; chakra_trace_link matches host ops to Kineto ops by rf_id"
                )

        left_out = len(trace.nodes) - len(ops)
        if left_out:
            reachable = {op.id for op in ops}
            first = sorted(i for i in trace.nodes if i not in reachable)[:5]
            ids = ", ".join(str(i) for i in first) + (", ..." if left_out > 5 else "")
            logging.warning(
                f"{trace.source}: {left_out} of {len(trace.nodes)} nodes are not under the process root (orphans, "
                f"or nodes in a parent cycle; ids {ids}). They get no Kineto durations and no GPU nodes."
            )
        logging.debug(f"Extracted {len(ops)} operators from Chakra host execution trace.")
        return ops

    def load_sync_dependencies(
        self, rank: int, kineto_file: str, annotation: str = "ProfilerStep", instance_id: int = 0
    ) -> Dict[int, List[int]]:
        """
        Load synchronization dependencies using Holistic Trace Analysis (HTA).

        Holistic Trace Analysis (HTA) provides various features for trace analysis, one of which is critical path
        analysis. This feature identifies dependencies between GPU and CPU operators that are in the critical path.
        This method leverages HTA's critical path analysis to determine synchronization points and dependencies,
        returning them as a dictionary.

        Args:
            rank (int): Rank for the input Kineto trace.
            kineto_file (str): Path to the Kineto trace file.
            annotation (str): Annotation to use for the analysis. Defaults to "ProfilerStep".
            instance_id (int): Instance ID for the analysis. Defaults to 0.

        Returns:
            Dict[int, List[int]]: A dictionary mapping end event's external ID to a list of start event's external IDs
                that have synchronization dependencies.
        """
        sync_dependencies = {}
        absolute_kineto_file = os.path.abspath(kineto_file)
        trace_dir = os.path.dirname(absolute_kineto_file)
        kineto_file_base = os.path.basename(kineto_file)
        trace_analysis = TraceAnalysis(trace_dir=trace_dir, trace_files={rank: kineto_file_base})
        try:
            analysis = trace_analysis.critical_path_analysis(rank=rank, annotation=annotation, instance_id=instance_id)
            if analysis is None:
                # HTA returns None when the trace has no event for the annotation. A trace from profiler.start() and
                # profiler.stop() has no ProfilerStep events, because only profiler.step() adds them.
                logging.warning(
                    f"{kineto_file}: no '{annotation}' event, so HTA cannot find synchronization dependencies. "
                    "Linking without them. Call profiler.step() to record ProfilerStep events."
                )
                return sync_dependencies
            cp_graph, success = analysis
            if not success:
                logging.error("Critical path analysis completed but failed to load Critical Path Graph.")
                return sync_dependencies

        except ValueError as e:
            logging.error("Critical path analysis encountered an invalid graph structure: %s", e)
            # Optionally, you could log more details or include rank-specific information if relevant
            return sync_dependencies

        raw_events = trace_analysis.t.get_raw_trace_for_one_rank(rank=rank)["traceEvents"]
        for edge in cp_graph.critical_path_edges_set:
            if edge.type in [CPEdgeType.SYNC_DEPENDENCY]:
                start_event_id, end_event_id = cp_graph.get_events_for_edge(edge)
                start_event, end_event = raw_events[start_event_id], raw_events[end_event_id]
                if "External id" in end_event["args"] and "External id" in start_event["args"]:
                    start_event_external_id = start_event["args"]["External id"]
                    end_event_external_id = end_event["args"]["External id"]
                    start_event_name = start_event["name"]
                    end_event_name = end_event["name"]
                    if start_event_external_id != end_event_external_id:
                        logging.info(
                            f"Sync dep: start_event_id {start_event_id}, end_event_id {end_event_id}, "
                            f"start_ext_id {start_event_external_id}, end_ext_id {end_event_external_id}, "
                            f"start_event_name '{start_event_name}', end_event_name '{end_event_name}'"
                        )
                        sync_dependencies.setdefault(end_event_external_id, []).append(start_event_external_id)
                else:
                    logging.warning(
                        f"Synchronization dependency from event {start_event_id} to event {end_event_id} will "
                        "not be considered due to missing external IDs."
                    )

        return sync_dependencies

    def enforce_inter_thread_order(
        self, kineto_tid_cpu_ops_map: Dict[int, List[KinetoOperator]], threshold: int = 1000
    ) -> Dict[int, List[KinetoOperator]]:
        """
        Enforce order between groups of operators in different threads.

        In Kineto traces with multiple threads, operators are executed in turns, creating groups. This function
        identifies these groups by detecting significant gaps in execution within each thread. It then establishes
        dependencies between these groups across different threads, ensuring the final Chakra execution traces reflect
        inter-thread dependencies realistically.

        An isolated group is formed when there's a significant gap in execution within a thread. Each new group relies
        on the last CPU operator from other threads, enforcing order and dependency across threads.

        Args:
            kineto_tid_cpu_ops_map (Dict[int, List[KinetoOperator]]): Kineto CPU operators grouped by thread ID.
            threshold (int): Threshold for significant gap detection in microseconds, used to define group boundaries.

        Returns:
            Dict[int, List[KinetoOperator]]: Updated map with enforced inter-thread order.
        """
        logging.debug("Enforcing inter-thread order in Kineto traces.")

        with ThreadPoolExecutor() as executor:
            futures = {
                executor.submit(
                    self.process_thread_inter_thread_order, tid, ops, kineto_tid_cpu_ops_map, threshold
                ): tid
                for tid, ops in kineto_tid_cpu_ops_map.items()
            }

            for future in as_completed(futures):
                tid = futures[future]
                future.result()
                logging.debug(f"Thread {tid} dependencies processed.")

        return kineto_tid_cpu_ops_map

    def process_thread_inter_thread_order(
        self, tid: int, ops: List[KinetoOperator], ops_by_tid: Dict[int, List[KinetoOperator]], threshold: int
    ) -> None:
        """
        Process a single thread's operators to enforce inter-thread order.

        Args:
            tid (int): Thread ID.
            ops (List[KinetoOperator]): List of Kineto operators for the thread.
            ops_by_tid (Dict[int, List[KinetoOperator]]): Kineto operators grouped by thread ID.
            threshold (int): Threshold for significant gap detection in microseconds.
        """
        logging.debug(f"Thread {tid}: Identifying gaps for dependency linking with threshold {threshold}us.")
        sorted_ops = sorted(ops, key=lambda op: op.timestamp)
        last_cpu_node_rf_id = None

        for i, op in enumerate(sorted_ops):
            if (
                i == 0
                or (sorted_ops[i].timestamp - sorted_ops[i - 1].timestamp - sorted_ops[i - 1].inclusive_dur) > threshold
            ):
                last_cpu_node_rf_id = self.find_last_cpu_node_before_timestamp(ops_by_tid, tid, op.timestamp)
                if last_cpu_node_rf_id:
                    logging.debug(
                        f"Thread {tid}: Linking op '{op.name}' to CPU node before gap with rf_id "
                        f"'{last_cpu_node_rf_id}'."
                    )

            if last_cpu_node_rf_id:
                op.inter_thread_dep = last_cpu_node_rf_id

    def find_last_cpu_node_before_timestamp(
        self,
        ops_by_tid: Dict[int, List[KinetoOperator]],
        exclude_tid: int,
        timestamp: int,
    ) -> Optional[int]:
        """
        Find the last CPU node ID before a given timestamp in threads other than the excluded one.

        This ID is used to establish dependencies between groups across threads.

        Args:
            ops_by_tid (Dict[int, List[KinetoOperator]]): Operators grouped by thread ID.
            exclude_tid (int): Thread ID to exclude from the search.
            timestamp (int): Timestamp to compare against.

        Returns:
            Optional[int]: The ID of the last CPU node found, or None if not found.
        """
        logging.debug(f"Finding last CPU node before timestamp {timestamp} excluding thread {exclude_tid}.")
        last_cpu_node = None
        last_cpu_node_rf_id = None
        latest_timestamp = 0
        for tid, ops in ops_by_tid.items():
            if tid != exclude_tid:
                for op in sorted(ops, key=lambda op: op.timestamp):
                    if (
                        (op.category in ["cpu_op", "user_annotation"])
                        and (op.timestamp < timestamp)
                        and (op.timestamp > latest_timestamp)
                    ):
                        last_cpu_node = op
                        latest_timestamp = op.timestamp
                        last_cpu_node_rf_id = op.rf_id
        if last_cpu_node:
            logging.debug(f"Last CPU node before timestamp {timestamp} found: {last_cpu_node}")
        return last_cpu_node_rf_id

    def enforce_sync_dep(
        self,
        kineto_external_id_to_kineto_op_map: Dict[int, KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        kineto_tid_ops_map: Dict[int, List[KinetoOperator]],
        sync_deps: Dict[int, List[int]],
    ):
        """
        Enforces synchronization order by storing Kineto ops that have synchronization dependency.

        Args:
            kineto_external_id_to_kineto_op_map (Dict[int, KinetoOperator]): Mapping between external ID and Kineto
                operators.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps for the Kineto CPU operators.
            kineto_tid_ops_map (Dict[int, List[KinetoOperator]]): Kineto operators grouped by thread ID.
            sync_deps (Dict[int, List[int]]): A dictionary mapping end event's external ID to a list of start event's
                external IDs that have synchronization dependencies.
        """
        logging.info("Enforcing sync order in Kineto traces.")

        with ThreadPoolExecutor() as executor:
            futures = {
                executor.submit(
                    self.process_thread_sync_dep,
                    kineto_external_id_to_kineto_op_map,
                    sorted_kineto_cpu_ops,
                    sorted_kineto_cpu_op_ts,
                    tid,
                    ops,
                    sync_deps,
                ): tid
                for tid, ops in kineto_tid_ops_map.items()
            }

            for future in as_completed(futures):
                tid = futures[future]
                future.result()
                logging.debug(f"Thread {tid} sync dependencies processed.")

    def process_thread_sync_dep(
        self,
        kineto_external_id_to_kineto_op_map: Dict[int, KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        tid: int,
        ops: List[KinetoOperator],
        sync_deps: Dict[int, List[int]],
    ) -> None:
        """
        Process synchronization dependencies for a specific thread.

        This method identifies synchronization dependencies for each operator within the current thread
        and updates the `sync_dep` attribute of each operator accordingly.

        Args:
            kineto_external_id_to_kineto_op_map (Dict[int, KinetoOperator]): Mapping between external ID and Kineto
                operators.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps for the Kineto CPU operators.
            tid (int): The current thread ID being processed.
            ops (List[KinetoOperator]): Kineto operators.
            sync_deps (Dict[int, List[int]]): A dictionary mapping end event's external ID to a list of start event's
                external IDs that have synchronization dependencies.
        """
        logging.info(f"Thread {tid}: Identifying synchronization dependency.")
        for op in ops:
            if op.external_id in sync_deps:
                sync_start_external_ids = sync_deps[op.external_id]

                for external_id in sync_start_external_ids:
                    if external_id in kineto_external_id_to_kineto_op_map:
                        start_sync_op = kineto_external_id_to_kineto_op_map[external_id]

                        # Find the closest Kineto operator with a start time later than the current op's timestamp
                        closest_start_kineto_op = self.find_closest_start_kineto_op(
                            op, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts
                        )

                        # Add the external ID of the start_sync_op to closest_start_kineto_op.sync_dep if not present
                        if (closest_start_kineto_op is not None) and (
                            start_sync_op not in closest_start_kineto_op.sync_dep
                        ):
                            start_sync_op.sync_dep.append(closest_start_kineto_op)
                            logging.info(
                                f"Sync dependency: end op {closest_start_kineto_op.name} "
                                f"(external_id: {closest_start_kineto_op.external_id}, "
                                f"timestamp: {closest_start_kineto_op.timestamp})"
                                f" -> start op {start_sync_op.name} (external_id: {start_sync_op.external_id})"
                            )

    def find_closest_start_kineto_op(
        self, op: KinetoOperator, sorted_kineto_cpu_ops: List[KinetoOperator], sorted_kineto_cpu_op_ts: List[int]
    ) -> Optional[KinetoOperator]:
        """
        Find the closest start Kineto operator that occurs after the given operator's timestamp.

        Args:
            op (KinetoOperator): The current Kineto operator.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps for the Kineto CPU operators.

        Returns:
            Optional[KinetoOperator]: The closest start Kineto operator found, or None if not found.
        """
        index = bisect.bisect_right(sorted_kineto_cpu_op_ts, op.timestamp)
        closest_start_kineto_op = None

        for i in range(index, len(sorted_kineto_cpu_op_ts)):
            potential_sync_op = sorted_kineto_cpu_ops[i]
            if potential_sync_op.timestamp > op.timestamp:
                closest_start_kineto_op = potential_sync_op
                break

        return closest_start_kineto_op

    def enforce_stream_wait_dep(
        self, kineto_gpu_ops: List[KinetoOperator], kineto_tid_ops_map: Dict[int, List[KinetoOperator]]
    ) -> None:
        """
        Add GPU-to-GPU dependencies for cudaStreamWaitEvent calls.

        cudaEventRecord captures the work submitted to a stream so far, and cudaStreamWaitEvent makes another stream
        wait for that work. The first GPU operator submitted to the waiting stream after the wait therefore depends on
        the last GPU operator submitted to the recording stream before the record. CUDA correlation IDs follow the
        order of the API calls, so they place the record and wait calls among the kernel launches.

        Kineto records the wait only with `_ExperimentalConfig(enable_cuda_sync_events=True)`.

        Args:
            kineto_gpu_ops (List[KinetoOperator]): Kineto GPU operators.
            kineto_tid_ops_map (Dict[int, List[KinetoOperator]]): Kineto operators grouped by thread ID, including
                the CUDA sync events.
        """
        stream_ops: Dict[int, List[KinetoOperator]] = {}
        for gpu_op in sorted(kineto_gpu_ops, key=lambda op: op.correlation):
            if gpu_op.stream is not None:
                stream_ops.setdefault(gpu_op.stream, []).append(gpu_op)
        stream_correlations = {stream: [op.correlation for op in ops] for stream, ops in stream_ops.items()}

        for ops in kineto_tid_ops_map.values():
            for wait in ops:
                record_correlation = wait.wait_on_event_record_correlation
                src_stream, dst_stream = wait.wait_on_stream, wait.stream
                if (
                    not wait.is_stream_wait_event()
                    or src_stream is None
                    or dst_stream is None
                    or src_stream == dst_stream
                    or record_correlation is None
                    or record_correlation < 0  # The event was recorded before the trace started.
                ):
                    continue
                src_index = bisect.bisect_left(stream_correlations.get(src_stream, []), record_correlation) - 1
                dst_index = bisect.bisect_right(stream_correlations.get(dst_stream, []), wait.correlation)
                if src_index < 0 or dst_index >= len(stream_ops.get(dst_stream, [])):
                    logging.debug(f"No GPU operators found for stream wait event: {wait}")
                    continue

                src, dst = stream_ops[src_stream][src_index], stream_ops[dst_stream][dst_index]
                if src not in dst.stream_wait_dep:
                    dst.stream_wait_dep.append(src)
                    logging.debug(f"Stream wait dependency: {src.name} (stream {src.stream}) -> {dst.name}")

    def enforce_blocking_call_dep(
        self,
        kineto_tid_ops_map: Dict[int, List[KinetoOperator]],
        kineto_gpu_ops: List[KinetoOperator],
        host_rf_ids: Set[int],
    ) -> None:
        """
        Turn the time a CPU operator spent blocked on the GPU into a dependency on the GPU operator it waited for.

        Kineto counts the wait of a blocking CUDA call (`.item()`, `.cpu()`, a synchronize) in the duration of the
        CPU operator that makes it. The wait is not host work: GPU operators with their own durations set its length.

        For each blocking CUDA call (KinetoOperator.is_blocking_cuda_op):
        - A memory copy waited for the GPU operator it launched. A synchronize waited for the GPU operator that
          finished last during the call: Kineto does not record which work it waited for.
        - The time from the start of the call to the end of that GPU operator is taken out of the exclusive duration
          of the innermost CPU operator around the call.
        - The first CPU operator the thread starts after the call gets a sync dependency on that GPU operator.

        A call during which that GPU operator did not finish is left as it is.

        Args:
            kineto_tid_ops_map (Dict[int, List[KinetoOperator]]): Kineto operators grouped by thread ID, including
                the CUDA runtime calls.
            kineto_gpu_ops (List[KinetoOperator]): Kineto GPU operators.
            host_rf_ids (Set[int]): Record function IDs of the host operators. A CPU operator without one of them
                has no node to carry a dependency.
        """
        gpu_ops_by_end = sorted(kineto_gpu_ops, key=_end)
        # -1 stands for an operator without a correlation ID.
        gpu_op_by_correlation = {op.correlation: op for op in kineto_gpu_ops if op.correlation != -1}
        moved_calls = 0
        moved_dur = 0

        for ops in kineto_tid_ops_map.values():
            blocking_calls = sorted((op for op in ops if op.is_blocking_cuda_op()), key=_start)
            if not blocking_calls:
                continue
            cpu_ops = sorted((op for op in ops if op.is_cpu_op()), key=_start)
            open_cpu_ops: List[KinetoOperator] = []
            started = 0

            for call in blocking_calls:
                awaited_gpu_op = self.find_awaited_gpu_op(call, gpu_op_by_correlation, gpu_ops_by_end)
                if awaited_gpu_op is None:
                    continue
                moved_calls += 1

                # The innermost CPU operator around the call made it. An operator that ended before the call
                # returned is around no later call either.
                while started < len(cpu_ops) and cpu_ops[started].timestamp <= call.timestamp:
                    open_cpu_ops.append(cpu_ops[started])
                    started += 1
                while open_cpu_ops and _end(open_cpu_ops[-1]) < _end(call):
                    open_cpu_ops.pop()
                if open_cpu_ops:
                    blocked_dur = _end(awaited_gpu_op) - call.timestamp
                    moved_dur += blocked_dur
                    # Kineto times are in microseconds, with nanosecond resolution at most.
                    open_cpu_ops[-1].exclusive_dur = max(0, round(open_cpu_ops[-1].exclusive_dur - blocked_dur, 3))

                first_after_call = bisect.bisect_left(cpu_ops, _end(call), key=_start)
                resumed_cpu_op = next(
                    (cpu_ops[i] for i in range(first_after_call, len(cpu_ops)) if cpu_ops[i].rf_id in host_rf_ids),
                    None,
                )
                if resumed_cpu_op is not None and resumed_cpu_op not in awaited_gpu_op.sync_dep:
                    awaited_gpu_op.sync_dep.append(resumed_cpu_op)
                    logging.debug(
                        f"{call.name} at {call.timestamp}: {resumed_cpu_op.name} waits for {awaited_gpu_op.name}"
                    )

        if moved_calls:
            logging.info(f"Blocking CUDA calls: {moved_calls} turned into dependencies ({moved_dur:.0f} us).")

    @staticmethod
    def find_awaited_gpu_op(
        call: KinetoOperator, gpu_op_by_correlation: Dict[int, KinetoOperator], gpu_ops_by_end: List[KinetoOperator]
    ) -> Optional[KinetoOperator]:
        """Return the GPU operator a blocking CUDA call waited for, or None if it did not finish during the call."""
        # A memory copy launched a GPU operator, which has its correlation ID. A synchronize launched none.
        gpu_op = gpu_op_by_correlation.get(call.correlation)
        if gpu_op is None:
            index = bisect.bisect_right(gpu_ops_by_end, _end(call), key=_end) - 1
            if index < 0:
                return None
            gpu_op = gpu_ops_by_end[index]
        return gpu_op if call.timestamp < _end(gpu_op) <= _end(call) else None

    def link_traces(
        self,
        chakra_host_trace_data: Dict,
        host_ops: List[HostNode],
        kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        kineto_correlation_cuda_runtime_map: Dict[int, KinetoOperator],
        kineto_rf_id_to_device_op_map: Dict[int, KinetoOperator],
        kineto_gpu_ops: List[KinetoOperator],
        kineto_thread_debug: Dict[int, Tuple[int, int]],
        kineto_process_start_time: int,
        kineto_process_end_time: int,
        kineto_external_id_to_kineto_op_map: Dict[int, KinetoOperator],
    ) -> Dict:
        """
        Link Chakra Host ET and Chakra Device ET to produce an enhanced Chakra ET (ET +).

        Args:
            chakra_host_trace_data (Dict): The Chakra host execution trace as read (HostTrace.raw). Not modified.
            host_ops (List[HostNode]): List of Chakra host operators.
            kineto_cpu_ops (List[KinetoOperator]): List of Kineto CPU operators.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps for the Kineto CPU operators.
            kineto_correlation_cuda_runtime_map (Dict[int, KinetoOperator]): Mapping between correlation IDs and
                kernel-launching CUDA runtime operators.
            kineto_rf_id_to_device_op_map (Dict[int, KinetoOperator]): Mapping between rf_id and Kineto operators.
            kineto_gpu_ops (List[KinetoOperator]): List of Kineto GPU operators.
            kineto_thread_debug (Dict[int, Tuple[int, int]]): debugrmation about threads, mapping thread IDs to a tuple
                of start and end times.
            kineto_process_start_time (int): Start time of the process, based on the earliest operator timestamp.
            kineto_process_end_time (int): End time of the process, based on the latest operator timestamp.
            kineto_external_id_to_kineto_op_map (Dict[int, KinetoOperator]): Mapping between external ID and Kineto
                operators.

        Returns:
            Dict: The enhanced Chakra Host Execution Trace (ET+).
        """
        logging.debug("Starting the process of linking Chakra host and device traces.")
        (
            kineto_cpu_ops,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
        ) = self.add_thread_and_process_annotations(
            kineto_cpu_ops,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
            kineto_thread_debug,
            kineto_process_start_time,
            kineto_process_end_time,
        )
        (
            host_op_id_to_kineto_ops_map,
            host_op_id_to_inclusive_dur_map,
            host_op_id_to_exclusive_dur_map,
            host_op_id_to_timestamp_map,
            host_op_id_to_inter_thread_dep_map,
        ) = self.map_host_to_device_ops(
            host_ops,
            kineto_cpu_ops,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
            kineto_correlation_cuda_runtime_map,
            kineto_rf_id_to_device_op_map,
            kineto_gpu_ops,
            kineto_external_id_to_kineto_op_map,
        )
        chakra_execution_trace_plus_data = self.construct_et_plus_data(
            chakra_host_trace_data,
            host_op_id_to_kineto_ops_map,
            host_op_id_to_inclusive_dur_map,
            host_op_id_to_exclusive_dur_map,
            host_op_id_to_timestamp_map,
            host_op_id_to_inter_thread_dep_map,
        )
        logging.debug("Traces have been successfully linked.")
        return chakra_execution_trace_plus_data

    def add_thread_and_process_annotations(
        self,
        kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        kineto_thread_debug: Dict[int, Tuple[int, int]],
        kineto_process_start_time: int,
        kineto_process_end_time: int,
    ) -> Tuple[List[KinetoOperator], List[KinetoOperator], List[int]]:
        """
        Add thread and process annotations to Kineto operators based on previously tracked timing debugrmation.

        These annotations are crucial for aligning Kineto operators with Chakra host nodes, ensuring completeness and
        compatibility of trace data for analysis. This method uses the process start and end times, as well as thread
        start and end times, collected during the categorization process to insert appropriate annotations directly
        into the Kineto operators list.
        """
        logging.debug("Adding process and thread annotations to Kineto operators.")

        # Insert process annotation operator. This operator represents the
        # overall time span of the trace process.
        process_annotation_op = KinetoOperator(
            {
                "name": PROCESS_ANNOTATION,
                "ts": kineto_process_start_time,
                "inclusive_dur": kineto_process_end_time - kineto_process_start_time,
                "exclusive_dur": 0,  # Process exclusive duration not applicable
            }
        )
        kineto_cpu_ops.insert(0, process_annotation_op)
        logging.debug(
            "Process annotation added with start time {} and duration {}.".format(
                kineto_process_start_time,
                kineto_process_end_time - kineto_process_start_time,
            )
        )

        # Insert thread annotation operators for each thread. These annotations
        # are crucial for understanding thread-level execution within the trace.
        for tid, (start_ts, end_ts) in kineto_thread_debug.items():
            inclusive_dur = end_ts - start_ts
            thread_annotation_op = KinetoOperator(
                {
                    "name": THREAD_ANNOTATION,
                    "ts": start_ts,
                    "inclusive_dur": inclusive_dur,
                    # Exclusive duration is set to zero in the final annotation. This is to avoid constraining
                    # the execution schedule to the original trace, allowing more flexibility in analyzing
                    # dependencies without being bound by specific execution timings.
                    "exclusive_dur": 0,
                }
            )
            # Find the correct position to insert the thread annotation
            position = next(
                (i for i, op in enumerate(kineto_cpu_ops) if op.tid == tid and op.timestamp >= start_ts),
                None,
            )
            if position is not None:
                kineto_cpu_ops.insert(position, thread_annotation_op)
            else:
                kineto_cpu_ops.append(thread_annotation_op)
            logging.debug(
                "Thread {} annotation added with start time {} and duration {}.".format(tid, start_ts, inclusive_dur)
            )

        sorted_kineto_cpu_ops = sorted(kineto_cpu_ops, key=lambda op: op.timestamp)
        sorted_kineto_cpu_op_ts = [op.timestamp for op in sorted_kineto_cpu_ops]

        return kineto_cpu_ops, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts

    def map_host_to_device_ops(
        self,
        host_ops: List[HostNode],
        kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        kineto_correlation_cuda_runtime_map: Dict[int, KinetoOperator],
        kineto_rf_id_to_device_op_map: Dict[int, KinetoOperator],
        kineto_gpu_ops: List[KinetoOperator],
        kineto_external_id_to_kineto_op_map,
    ) -> Tuple[
        Dict[int, List[KinetoOperator]],
        Dict[int, int],
        Dict[int, int],
        Dict[int, int],
        Dict[int, int],
    ]:
        """Map Chakra host operators to corresponding device operators."""
        logging.debug("Mapping Charka host operators to corresponding device operators.")
        cpu_external_id_to_gpu_ops_map = self.group_gpu_ops_by_cpu_launchers(
            kineto_gpu_ops, kineto_correlation_cuda_runtime_map, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts
        )

        host_op_id_to_kineto_ops_map = {}
        host_op_id_to_inclusive_dur_map = {}
        host_op_id_to_exclusive_dur_map = {}
        host_op_id_to_timestamp_map = {}
        host_op_id_to_inter_thread_dep_map = {}

        for host_op in progress(host_ops, "Mapping host ops"):
            if host_op.rf_id in kineto_rf_id_to_device_op_map:
                kineto_op = kineto_rf_id_to_device_op_map[host_op.rf_id]
                if kineto_op is None:
                    logging.warning(
                        f"No corresponding Kineto op found for Chakra host op ID: {host_op.id}, Name: '{host_op.name}'."
                    )
                    continue
                (
                    host_op_id_to_kineto_ops_map[host_op.id],
                    host_op_id_to_inclusive_dur_map[host_op.id],
                    host_op_id_to_exclusive_dur_map[host_op.id],
                    host_op_id_to_timestamp_map[host_op.id],
                    host_op_id_to_inter_thread_dep_map[host_op.id],
                ) = self.link_ops(
                    host_op,
                    kineto_op,
                    cpu_external_id_to_gpu_ops_map,
                    kineto_rf_id_to_device_op_map,
                    kineto_external_id_to_kineto_op_map,
                )

        logging.debug("Completed mapping of Chakra host operators to Kineto operators.")
        return (
            host_op_id_to_kineto_ops_map,
            host_op_id_to_inclusive_dur_map,
            host_op_id_to_exclusive_dur_map,
            host_op_id_to_timestamp_map,
            host_op_id_to_inter_thread_dep_map,
        )

    def group_gpu_ops_by_cpu_launchers(
        self,
        kineto_gpu_ops: List[KinetoOperator],
        kineto_correlation_cuda_runtime_map: Dict[int, KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
    ) -> Dict[int, List[KinetoOperator]]:
        """
        Group GPU operators based on their corresponding CPU launchers.

        This is determined by the 'external_id' which links GPU operators to their initiating CPU launcher events.

        Args:
            kineto_gpu_ops (List[KinetoOperator]): List of Kineto GPU operators.
            kineto_correlation_cuda_runtime_map (Dict[int, KinetoOperator]): Mapping between correlation IDs and
                kernel-launching CUDA runtime operators.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps extracted from Kineto operators for
                efficient temporal queries.

        Returns:
            Dict[int, List[KinetoOperator]]: Mapping from CPU launch event indices to GPU operators.

        Raises:
            ValueError: If 'external_id' is missing for any GPU operator.
        """
        cpu_external_id_to_gpu_ops_map = {}
        for gpu_op in kineto_gpu_ops:
            parent_cpu_op = self.find_parent_cpu_op(
                gpu_op, kineto_correlation_cuda_runtime_map, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts
            )
            if not parent_cpu_op:
                warning_msg = f"Missing parent CPU operator for GPU op '{gpu_op.name}'. Orphaned GPU operator."
                logging.warning(warning_msg)
                continue

            if parent_cpu_op.external_id == "":
                error_msg = (
                    f"Missing 'external_id' for CPU operator {parent_cpu_op.name}. "
                    f"Cannot link GPU op {gpu_op.name} to {parent_cpu_op.name}."
                )
                logging.warning(error_msg)
                continue

            logging.debug(f"group_gpu_ops_by_cpu_launchers '{parent_cpu_op.name}' -> '{gpu_op.name}'")

            cpu_external_id_to_gpu_ops_map.setdefault(parent_cpu_op.external_id, []).append(gpu_op)

        return cpu_external_id_to_gpu_ops_map

    def find_parent_cpu_op(
        self,
        kineto_gpu_op: KinetoOperator,
        kineto_correlation_cuda_runtime_map: Dict[int, KinetoOperator],
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
    ) -> Optional[KinetoOperator]:
        """
        Find the parent CPU operator for a given GPU operator by identifying the corresponding CUDA runtime operator.

        It then locates the closest preceding CPU operator based on the CUDA runtime's timestamp, considering the
        temporal distance between the GPU operation's start and the initiating CPU operation.

        Args:
            kineto_gpu_op (KinetoOperator): The GPU operator.
            kineto_correlation_cuda_runtime_map (Dict[int, KinetoOperator]): Mapping between correlation IDs and
                kernel-launching CUDA runtime operators.
            sorted_kineto_cpu_ops (List[KinetoOperator]): Sorted list of Kineto CPU operators.
            sorted_kineto_cpu_op_ts (List[int]): Sorted list of timestamps extracted from Kineto operators for
                efficient temporal queries.

        Returns:
            Optional[KinetoOperator]: The parent CPU operator if found.

        Raises:
            ValueError: If no CUDA runtime operator is found for the given correlation ID.
        """
        if kineto_gpu_op.correlation not in kineto_correlation_cuda_runtime_map:
            warning_msg = (
                f"No CUDA runtime operator found for correlation ID {kineto_gpu_op.correlation}. "
                "This is not a common case, and there should be a corresponding CUDA runtime operator for a given GPU "
                "kernel operator. It can be a case where CUDA runtime operators are not properly identified and added "
                "to the map, kineto_correlation_cuda_runtime_map. Please manually check if the corresponding CUDA "
                "runtime operator with the correlation is dropped by mistake. It is likely that it is because of "
                "incomplete map, cuda_launch_operations, in is_kernel_launch_op. Please update the map properly to "
                "cover all CUDA runtime launch operators."
            )
            logging.warning(warning_msg)
            return None

        kineto_runtime_op = kineto_correlation_cuda_runtime_map[kineto_gpu_op.correlation]
        kineto_gpu_op.tid = kineto_runtime_op.tid
        logging.debug(
            f"Found CUDA runtime operation '{kineto_runtime_op.name}' for GPU operator '{kineto_gpu_op.name}'."
        )

        # Find the closest CPU operator that precedes the CUDA runtime operation
        parent_cpu_op = self.find_closest_op(
            kineto_gpu_op, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts, kineto_runtime_op.timestamp
        )
        if not parent_cpu_op:
            logging.warning(
                f"No parent CPU operator found for GPU operator '{kineto_gpu_op.name}' "
                f"linked to CUDA runtime operation '{kineto_runtime_op.name}' "
                f"(ts: {kineto_runtime_op.timestamp})."
            )

        return parent_cpu_op

    def find_closest_op(
        self,
        kineto_gpu_op: KinetoOperator,
        sorted_kineto_cpu_ops: List[KinetoOperator],
        sorted_kineto_cpu_op_ts: List[int],
        ts: int,
    ) -> Optional[KinetoOperator]:
        """
        Find the Kineto operator that is closest in start time to a given timestamp and that covers the timestamp.

        Args:
            kineto_gpu_op (KinetoOperator): The GPU operator being compared.
            sorted_kineto_cpu_ops (List[KinetoOperator]): List of Kineto operators.
            sorted_kineto_cpu_op_ts (List[int]): List of timestamps for the sorted Kineto operators.
            ts (int): The timestamp to compare against.

        Returns:
            Optional[KinetoOperator]: The closest Kineto operator if found.
        """
        # Step 1: Find the initial closest index
        index = bisect.bisect_left(sorted_kineto_cpu_op_ts, ts)

        if index == 0:
            # All operators are later than the timestamp
            return None

        # Step 2: Find the closest operator
        tid_only_match = None  # Track the best operator with matching tid
        for i in range(index - 1, -1, -1):
            op = sorted_kineto_cpu_ops[i]
            # Skip 'nccl:coalesced' for NCCL-related GPU operations
            if "nccl" in kineto_gpu_op.name.lower() and op.name == "nccl:coalesced":
                continue
            # Return the operator matching both tid and external_id
            if op.tid == kineto_gpu_op.tid and op.external_id == kineto_gpu_op.external_id:
                return op
            # Track the tid_only_match operator with matching tid if no full match is found
            if tid_only_match is None and op.tid == kineto_gpu_op.tid:
                tid_only_match = op

        # Step 3: Return the best match or None if no match is found
        return tid_only_match

    def link_ops(
        self,
        host_op: HostNode,
        kineto_op: KinetoOperator,
        cpu_external_id_to_gpu_ops_map: Dict[int, List[KinetoOperator]],
        kineto_rf_id_to_device_op_map: Dict[int, KinetoOperator],
        kineto_external_id_to_kineto_op_map: Dict[int, KinetoOperator],
    ) -> Tuple[List[KinetoOperator], int, int, int, Optional[int]]:
        """
        Link a Chakra host operator to its corresponding Kineto operator and any associated GPU operators.

        Args:
            host_op (HostNode): Chakra host operator to link.
            kineto_op (KinetoOperator): Corresponding Kineto operator.
            cpu_external_id_to_gpu_ops_map (Dict[int, List[KinetoOperator]]): GPU ops mapping.
            kineto_rf_id_to_device_op_map (Dict[int, KinetoOperator]): Kineto operator mapping.
            kineto_external_id_to_kineto_op_map (Dict[int, KinetoOperator]): Mapping from external id to
                KinetoOperators.

        Returns:
            Tuple containing:
                - List[KinetoOperator]: The list of linked Kineto GPU operators.
                - int: The inclusive duration of the linked Kineto operator.
                - int: The exclusive duration of the linked Kineto operator.
                - int: The timestamp of the linked Kineto operator.
                - Optional[int]: The inter-thread dependency ID if present.
                - List[int]: List of synchronization dependency IDs.
        """
        kineto_op.host_op = host_op
        linked_gpu_ops = cpu_external_id_to_gpu_ops_map.get(kineto_op.external_id, [])
        inclusive_dur = kineto_op.inclusive_dur
        exclusive_dur = kineto_op.exclusive_dur
        timestamp = kineto_op.timestamp

        inter_thread_dep = self.get_inter_thread_dep(kineto_op, kineto_rf_id_to_device_op_map)

        self.link_gpu_ops(host_op, linked_gpu_ops)

        return linked_gpu_ops, inclusive_dur, exclusive_dur, timestamp, inter_thread_dep

    def get_inter_thread_dep(self, kineto_op, kineto_rf_id_to_device_op_map):
        """
        Retrieve the inter-thread dependency ID for a given Kineto operator.

        This method finds the corresponding Chakra host operator ID for the inter-thread dependency if it exists.

        Args:
            kineto_op (KinetoOperator): The Kineto operator being processed.
            kineto_rf_id_to_device_op_map (Dict[int, KinetoOperator]): Mapping from rf_id to Kineto operators.

        Returns:
            Optional[int]: The Chakra host operator ID for the inter-thread dependency if it exists, otherwise None.
        """
        if kineto_op.inter_thread_dep:
            inter_thread_dep_kineto_op = kineto_rf_id_to_device_op_map[kineto_op.inter_thread_dep]
            if inter_thread_dep_kineto_op.host_op:
                return inter_thread_dep_kineto_op.host_op.id
        return None

    def link_gpu_ops(self, host_op: HostNode, kineto_gpu_ops: List[KinetoOperator]) -> None:
        """
        Link GPU operators to a Chakra host operator.

        Args:
            host_op (HostNode): The Chakra host operator to link to.
            kineto_gpu_ops (List[KinetoOperator]): GPU operators to link.
        """
        for gpu_op in kineto_gpu_ops:
            gpu_op.parent_host_op_id = host_op.id

    def construct_et_plus_data(
        self,
        chakra_host_trace_data: Dict,
        host_op_id_to_kineto_ops_map: Dict[int, List[KinetoOperator]],
        host_op_id_to_inclusive_dur_map: Dict[int, int],
        host_op_id_to_exclusive_dur_map: Dict[int, int],
        host_op_id_to_timestamp_map: Dict[int, int],
        host_op_id_to_inter_thread_dep_map: Dict[int, int],
    ) -> Dict:
        """
        Construct the enhanced Chakra Host Execution Trace (ET+) data structure.

        This method enriches the Chakra host execution trace with detailed performance data from the Kineto trace,
        offering a comprehensive view of the execution.

        Args:
            chakra_host_trace_data (Dict): The Chakra host execution trace as read (HostTrace.raw). Not modified.
            host_op_id_to_kineto_ops_map (Dict[int, List[KinetoOperator]]): Map from Chakra host op IDs to Kineto
                GPU ops.
            host_op_id_to_inclusive_dur_map (Dict[int, int]): Inclusive duration map for Chakra host ops.
            host_op_id_to_exclusive_dur_map (Dict[int, int]): Exclusive duration map for Chakra host ops.
            host_op_id_to_timestamp_map (Dict[int, int]): Timestamp map for Chakra host ops.
            host_op_id_to_inter_thread_dep_map (Dict[int, int]): Mapping of Chakra host operator IDs to IDs of
                latest CPU node from other threads before the gap.

        Returns:
            Dict: The constructed ET+ data.
        """
        logging.debug("Constructing ET+ data.")
        # The ET+ is built from a new top-level dict per node, so the parsed trace is never modified. Nested values
        # (inputs, outputs, attrs, ...) are shared: nothing below writes into them, only top-level keys of a node.
        pytorch_et_data = {**chakra_host_trace_data, "nodes": [dict(op) for op in chakra_host_trace_data["nodes"]]}

        sorted_nodes = sorted(pytorch_et_data["nodes"], key=lambda x: x["id"])
        gpu_ops = []
        for op in progress(sorted_nodes, "Building output"):
            gpu_ops += self.process_op_and_dependents(
                op,
                host_op_id_to_kineto_ops_map,
                host_op_id_to_inclusive_dur_map,
                host_op_id_to_exclusive_dur_map,
                host_op_id_to_timestamp_map,
                host_op_id_to_inter_thread_dep_map,
            )
        pytorch_et_data["nodes"] += gpu_ops

        # Add sync dependencies
        sync_dep_mapping = {}
        for gpu_op in gpu_ops:
            if "sync_dep_to" in gpu_op:
                for sync_dep_to in gpu_op["sync_dep_to"]:
                    if sync_dep_to not in sync_dep_mapping:
                        sync_dep_mapping[sync_dep_to] = []
                    sync_dep_mapping[sync_dep_to].append(gpu_op["id"])
                del gpu_op["sync_dep_to"]

        # Update parent-child relationships with new IDs
        sync_dep_by_new_id = {self.id_assigner.lookup_new_id(key): deps for key, deps in sync_dep_mapping.items()}
        sorted_nodes = sorted(pytorch_et_data["nodes"], key=lambda x: x["id"])
        for op in sorted_nodes:
            if op["id"] in sync_dep_by_new_id:
                op["sync_dep"] = sync_dep_by_new_id[op["id"]]
            if "ctrl_deps" in op:
                op["ctrl_deps"] = self.id_assigner.assign_or_retrieve_id(op["ctrl_deps"])
        self.add_stream_wait_dep(gpu_ops)

        return pytorch_et_data

    def add_stream_wait_dep(self, gpu_ops: List[Dict]) -> None:
        """
        Record each GPU operator's cross-stream dependencies as sync dependencies on GPU node IDs.

        Run this after every GPU operator has its ID in the linked trace.

        Args:
            gpu_ops (List[Dict]): GPU operators of the linked trace.
        """
        for gpu_op in gpu_ops:
            for src in gpu_op.pop("stream_wait_dep", []):
                if src.et_id is not None:
                    gpu_op.setdefault("sync_dep", []).append(src.et_id)

    def process_op_and_dependents(
        self,
        op: Dict,
        host_op_id_to_kineto_ops_map: Dict[int, List[KinetoOperator]],
        host_op_id_to_inclusive_dur_map: Dict[int, int],
        host_op_id_to_exclusive_dur_map: Dict[int, int],
        host_op_id_to_timestamp_map: Dict[int, int],
        host_op_id_to_inter_thread_dep_map: Dict[int, int],
    ) -> List[Dict]:
        """
        Process a single operator in the Chakra host trace, assign a unique ID, and process any dependent operators.

        Args:
            op (Dict): The operator to be processed.
            host_op_id_to_kineto_ops_map (Dict[int, List[KinetoOperator]]): Map from Chakra host op IDs to Kineto GPU
                ops.
            host_op_id_to_inclusive_dur_map (Dict[int, int]): Inclusive duration map for Chakra host ops.
            host_op_id_to_exclusive_dur_map (Dict[int, int]): Exclusive duration map for Chakra host ops.
            host_op_id_to_timestamp_map (Dict[int, int]): Timestamp map for Chakra host ops.
            host_op_id_to_inter_thread_dep_map (Dict[int, int]): Mapping of Chakra host operator IDs to IDs of latest
                CPU node from other threads before the gap.

        Returns:
            List[Dict]: A list of GPU operators processed and linked to the given operator.
        """
        orig_op_id = op["id"]
        new_op_id = self.id_assigner.assign_or_retrieve_id(orig_op_id)
        op["id"] = new_op_id

        # Update operator with Kineto data if available
        if orig_op_id in host_op_id_to_inclusive_dur_map:
            op["inclusive_dur"] = host_op_id_to_inclusive_dur_map[orig_op_id]
            op["exclusive_dur"] = host_op_id_to_exclusive_dur_map[orig_op_id]
            op["ts"] = host_op_id_to_timestamp_map[orig_op_id]
            if orig_op_id in host_op_id_to_inter_thread_dep_map:
                op["inter_thread_dep"] = self.id_assigner.lookup_new_id(host_op_id_to_inter_thread_dep_map[orig_op_id])
            else:
                op["inter_thread_dep"] = None

        # Process and append dependent GPU operators
        if orig_op_id in host_op_id_to_kineto_ops_map:
            gpu_ops = self.process_dependent_gpu_ops(op, orig_op_id, host_op_id_to_kineto_ops_map)
            host_op_id_to_kineto_ops_map.pop(orig_op_id)
            return gpu_ops
        return []

    def process_dependent_gpu_ops(
        self, cpu_op: Dict, orig_op_id: int, host_op_id_to_kineto_ops_map: Dict[int, List[KinetoOperator]]
    ) -> List[Dict]:
        """
        Create and return a list of GPU operators that are dependent on a specific CPU operator.

        The GPU operators are shallow copies of `cpu_op` with updated IDs and other relevant fields.

        Args:
            cpu_op (Dict): The Chakra host CPU operator.
            orig_op_id (int): The original ID of the CPU operator.
            host_op_id_to_kineto_ops_map (Dict[int, List[KinetoOperator]]): Map from host operator IDs to device
                operators

        Returns:
            List[Dict]: A list of processed GPU operators.
        """
        updated_gpu_ops = []
        dependent_gpu_ops = host_op_id_to_kineto_ops_map.get(orig_op_id, [])
        for gpu_op in sorted(dependent_gpu_ops, key=lambda x: x.timestamp):
            # Nested values (inputs, outputs, attrs, ...) are shared: nothing below mutates them, only top-level keys.
            # Clear sync_dep/sync_dep_to so in-place appends on GPU ops never mutate cpu_op or HostTrace.raw.
            new_gpu_op = dict(cpu_op)
            new_gpu_op.pop("sync_dep", None)
            new_gpu_op.pop("sync_dep_to", None)
            new_gpu_op_id = self.id_assigner.generate_new_id()
            new_gpu_op.update(
                {
                    "id": new_gpu_op_id,
                    "ctrl_deps": orig_op_id,
                    "cat": gpu_op.category,
                    "name": gpu_op.name,
                    "ph": gpu_op.phase,
                    "inclusive_dur": gpu_op.inclusive_dur,
                    "exclusive_dur": gpu_op.exclusive_dur,
                    "ts": gpu_op.timestamp,
                    "stream": gpu_op.stream,
                    **(
                        {"pg_name": gpu_op.pg_name}
                        if gpu_op.is_inter_gpu_comms_op() and gpu_op.pg_name is not None
                        else {}
                    ),
                }
            )
            gpu_op.et_id = new_gpu_op_id
            if gpu_op.stream_wait_dep:
                new_gpu_op["stream_wait_dep"] = gpu_op.stream_wait_dep
            updated_gpu_ops.append(new_gpu_op)

            for sync_dep in gpu_op.sync_dep:
                if sync_dep.host_op:
                    if "sync_dep_to" not in new_gpu_op:
                        new_gpu_op["sync_dep_to"] = []
                    if self.id_assigner.lookup_new_id(sync_dep.host_op.id) not in new_gpu_op["sync_dep_to"]:
                        new_gpu_op["sync_dep_to"].append(self.id_assigner.lookup_new_id(sync_dep.host_op.id))

        return updated_gpu_ops

    def dump_chakra_execution_trace_plus(self, chakra_execution_trace_plus_data: Dict, output_file: str) -> None:
        """
        Dump the enhanced Chakra execution trace plus data to a file.

        Args:
            chakra_execution_trace_plus_data (Dict): The constructed ET+ data.
            output_file (str): The file path where the ET+ data will be saved.
        """
        logging.debug(f"Starting to dump ET+ data to {output_file}.")

        if chakra_execution_trace_plus_data is None:
            logging.error("ET+ data not constructed. Please run construct_et_plus_data first.")
            return

        if "nodes" in chakra_execution_trace_plus_data:
            chakra_execution_trace_plus_data["nodes"] = sorted(
                chakra_execution_trace_plus_data["nodes"], key=lambda x: x["id"]
            )

        with (
            gzip.open(output_file, "wt", encoding="utf-8") if named_gz(output_file) else open(output_file, "w")
        ) as file:
            json.dump(chakra_execution_trace_plus_data, file, indent=4)
        logging.debug(f"ET+ data dumped to {output_file}.")
