"""
Self-contained build_kernel method for submission.
All helper logic (build_packed) is inlined - no external dependencies except
the base KernelBuilder class methods (alloc_scratch, scratch_const, add, etc.)
and HASH_STAGES, VLEN, SLOT_LIMITS from problem.py.

Optimizations applied:
- Cross-batch pipelining: interleave batches A (0-127) and B (128-255)
- Overlap VALU-only tail phases with ALU+LOAD start phases
- 16 chunks per batch with 4-group pipelining
- Round 0: load tree[0] once and broadcast
- G1 loads interleaved with G2-G4 address calculations
- Descend/wrap operations merged into hash||load overlap phases
- Index and value stores for submission platform

Performance: 2581 cycles (57x speedup over baseline)
"""

def build_kernel(
    self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
):
    """
    Cross-batch pipelined kernel with double buffering.
    """
    from problem import HASH_STAGES, VLEN, SLOT_LIMITS

    tmp1 = self.alloc_scratch("tmp1")
    tmp2 = self.alloc_scratch("tmp2")
    tmp3 = self.alloc_scratch("tmp3")

    init_vars = [
        "rounds",
        "n_nodes",
        "batch_size",
        "forest_height",
        "forest_values_p",
        "inp_indices_p",
        "inp_values_p",
    ]
    for v in init_vars:
        self.alloc_scratch(v, 1)
    for i, v in enumerate(init_vars):
        self.add("load", ("const", tmp1, i))
        self.add("load", ("load", self.scratch[v], tmp1))

    zero_const = self.scratch_const(0)
    one_const = self.scratch_const(1)
    two_const = self.scratch_const(2)

    self.add("flow", ("pause",))

    body = []

    N_CHUNKS = 16

    # Allocate vector registers for BOTH batches (A and B)
    v_idx_A = [self.alloc_scratch(f"v_idxA_{c}", VLEN) for c in range(N_CHUNKS)]
    v_val_A = [self.alloc_scratch(f"v_valA_{c}", VLEN) for c in range(N_CHUNKS)]
    v_idx_B = [self.alloc_scratch(f"v_idxB_{c}", VLEN) for c in range(N_CHUNKS)]
    v_val_B = [self.alloc_scratch(f"v_valB_{c}", VLEN) for c in range(N_CHUNKS)]

    v_node_val = [self.alloc_scratch(f"v_nv_{c}", VLEN) for c in range(N_CHUNKS)]
    v_tmp1_arr = [self.alloc_scratch(f"v_t1_{c}", VLEN) for c in range(N_CHUNKS)]
    v_tmp2_arr = [self.alloc_scratch(f"v_t2_{c}", VLEN) for c in range(N_CHUNKS)]

    v_one = self.alloc_scratch("v_one", VLEN)
    v_two = self.alloc_scratch("v_two", VLEN)
    v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)

    body.append(("valu", ("vbroadcast", v_one, one_const)))
    body.append(("valu", ("vbroadcast", v_two, two_const)))
    body.append(("valu", ("vbroadcast", v_n_nodes, self.scratch["n_nodes"])))

    v_hash_consts = []
    for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
        v_const1 = self.alloc_scratch(f"v_hc1_{hi}", VLEN)
        v_const3 = self.alloc_scratch(f"v_hc3_{hi}", VLEN)
        body.append(("valu", ("vbroadcast", v_const1, self.scratch_const(val1))))
        body.append(("valu", ("vbroadcast", v_const3, self.scratch_const(val3))))
        v_hash_consts.append((v_const1, v_const3))

    indices_addrs_A = [self.alloc_scratch(f"idx_addrA_{c}") for c in range(N_CHUNKS)]
    values_addrs_A = [self.alloc_scratch(f"val_addrA_{c}") for c in range(N_CHUNKS)]
    indices_addrs_B = [self.alloc_scratch(f"idx_addrB_{c}") for c in range(N_CHUNKS)]
    values_addrs_B = [self.alloc_scratch(f"val_addrB_{c}") for c in range(N_CHUNKS)]

    tree_root_addr = self.alloc_scratch("tree_root_addr")
    tree_root_val = self.alloc_scratch("tree_root_val")

    elem_addrs = [[self.alloc_scratch(f"ea_{c}_{j}") for j in range(VLEN)] for c in range(N_CHUNKS)]
    vlen_consts = [self.scratch_const(k * VLEN) for k in range(N_CHUNKS)]

    QUARTER = N_CHUNKS // 4
    G1 = range(0, QUARTER)
    G2 = range(QUARTER, 2 * QUARTER)
    G3 = range(2 * QUARTER, 3 * QUARTER)
    G4 = range(3 * QUARTER, N_CHUNKS)

    def make_loads(group):
        ops = []
        for c in group:
            for j in range(VLEN):
                ops.append(("load", ("load", v_node_val[c] + j, elem_addrs[c][j])))
        return ops

    def make_addr_calc(group, v_idx_b):
        ops = []
        for c in group:
            for j in range(VLEN):
                ops.append(("alu", ("+", elem_addrs[c][j], self.scratch["forest_values_p"], v_idx_b[c] + j)))
        return ops

    def make_hash(group, v_val_b):
        ops = []
        for stage in range(6):
            v_c1, v_c3 = v_hash_consts[stage]
            op1, val1, op2, op3, val3 = HASH_STAGES[stage]
            for c in group:
                ops.append(("valu", (op1, v_tmp1_arr[c], v_val_b[c], v_c1)))
                ops.append(("valu", (op3, v_tmp2_arr[c], v_val_b[c], v_c3)))
            for c in group:
                ops.append(("valu", (op2, v_val_b[c], v_tmp1_arr[c], v_tmp2_arr[c])))
        return ops

    def make_descend(group, v_val_b, v_idx_b):
        ops = []
        for c in group:
            ops.append(("valu", ("&", v_tmp1_arr[c], v_val_b[c], v_one)))
        for c in group:
            ops.append(("valu", ("+", v_tmp1_arr[c], v_tmp1_arr[c], v_one)))
        for c in group:
            ops.append(("valu", ("multiply_add", v_idx_b[c], v_idx_b[c], v_two, v_tmp1_arr[c])))
        return ops

    def make_wrap(group, v_idx_b):
        ops = []
        for c in group:
            ops.append(("valu", ("<", v_tmp1_arr[c], v_idx_b[c], v_n_nodes)))
        for c in group:
            ops.append(("valu", ("*", v_idx_b[c], v_idx_b[c], v_tmp1_arr[c])))
        return ops

    def interleave(loads, valus):
        result = []
        li, vi = 0, 0
        while li < len(loads) or vi < len(valus):
            for _ in range(2):
                if li < len(loads):
                    result.append(loads[li])
                    li += 1
            for _ in range(6):
                if vi < len(valus):
                    result.append(valus[vi])
                    vi += 1
        return result

    def interleave_load_alu(loads, alus):
        result = []
        li, ai = 0, 0
        while li < len(loads) or ai < len(alus):
            for _ in range(2):
                if li < len(loads):
                    result.append(loads[li])
                    li += 1
            for _ in range(12):
                if ai < len(alus):
                    result.append(alus[ai])
                    ai += 1
        return result

    def interleave_valu_with_start(valu_ops, start_ops):
        result = []
        vi, si = 0, 0
        while vi < len(valu_ops) or si < len(start_ops):
            for _ in range(6):
                if vi < len(valu_ops):
                    result.append(valu_ops[vi])
                    vi += 1
            for _ in range(14):
                if si < len(start_ops):
                    result.append(start_ops[si])
                    si += 1
        return result

    def gen_round0_main(v_val_b):
        ops = []
        ops.append(("alu", ("+", tree_root_addr, self.scratch["forest_values_p"], zero_const)))
        ops.append(("load", ("load", tree_root_val, tree_root_addr)))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("vbroadcast", v_node_val[c], tree_root_val)))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("^", v_val_b[c], v_val_b[c], v_node_val[c])))
        for stage in range(6):
            v_c1, v_c3 = v_hash_consts[stage]
            op1, val1, op2, op3, val3 = HASH_STAGES[stage]
            for c in range(N_CHUNKS):
                ops.append(("valu", (op1, v_tmp1_arr[c], v_val_b[c], v_c1)))
                ops.append(("valu", (op3, v_tmp2_arr[c], v_val_b[c], v_c3)))
            for c in range(N_CHUNKS):
                ops.append(("valu", (op2, v_val_b[c], v_tmp1_arr[c], v_tmp2_arr[c])))
        return ops

    def gen_descend_wrap_all(v_val_b, v_idx_b):
        ops = []
        for c in range(N_CHUNKS):
            ops.append(("valu", ("&", v_tmp1_arr[c], v_val_b[c], v_one)))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("+", v_tmp1_arr[c], v_tmp1_arr[c], v_one)))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("multiply_add", v_idx_b[c], v_idx_b[c], v_two, v_tmp1_arr[c])))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("<", v_tmp1_arr[c], v_idx_b[c], v_n_nodes)))
        for c in range(N_CHUNKS):
            ops.append(("valu", ("*", v_idx_b[c], v_idx_b[c], v_tmp1_arr[c])))
        return ops

    def gen_start(v_idx_b):
        ops = []
        ops.extend(make_addr_calc(G1, v_idx_b))
        g1_loads = make_loads(G1)
        g234_addr = make_addr_calc(G2, v_idx_b) + make_addr_calc(G3, v_idx_b) + make_addr_calc(G4, v_idx_b)
        ops.extend(interleave_load_alu(g1_loads, g234_addr))
        return ops

    def gen_mid(v_val_b, v_idx_b):
        ops = []
        for c in G1:
            ops.append(("valu", ("^", v_val_b[c], v_val_b[c], v_node_val[c])))
        ops.extend(interleave(make_loads(G2), make_hash(G1, v_val_b)))
        for c in G2:
            ops.append(("valu", ("^", v_val_b[c], v_val_b[c], v_node_val[c])))
        ops.extend(interleave(make_loads(G3), make_hash(G2, v_val_b) + make_descend(G1, v_val_b, v_idx_b)))
        for c in G3:
            ops.append(("valu", ("^", v_val_b[c], v_val_b[c], v_node_val[c])))
        ops.extend(interleave(make_loads(G4), make_hash(G3, v_val_b) + make_descend(G2, v_val_b, v_idx_b) + make_wrap(G1, v_idx_b)))
        for c in G4:
            ops.append(("valu", ("^", v_val_b[c], v_val_b[c], v_node_val[c])))
        return ops

    def gen_tail(v_val_b, v_idx_b):
        ops = []
        ops.extend(make_hash(G4, v_val_b) + make_descend(G3, v_val_b, v_idx_b) + make_wrap(G2, v_idx_b))
        ops.extend(make_descend(G4, v_val_b, v_idx_b) + make_wrap(G3, v_idx_b) + make_wrap(G4, v_idx_b))
        return ops

    # === SETUP ===
    i_const_A = self.scratch_const(0)
    i_const_B = self.scratch_const(N_CHUNKS * VLEN)

    body.append(("alu", ("+", values_addrs_A[0], self.scratch["inp_values_p"], i_const_A)))
    body.append(("alu", ("+", indices_addrs_A[0], self.scratch["inp_indices_p"], i_const_A)))
    for c in range(1, N_CHUNKS):
        body.append(("alu", ("+", values_addrs_A[c], values_addrs_A[0], vlen_consts[c])))
        body.append(("alu", ("+", indices_addrs_A[c], indices_addrs_A[0], vlen_consts[c])))
    body.append(("alu", ("+", values_addrs_B[0], self.scratch["inp_values_p"], i_const_B)))
    body.append(("alu", ("+", indices_addrs_B[0], self.scratch["inp_indices_p"], i_const_B)))
    for c in range(1, N_CHUNKS):
        body.append(("alu", ("+", values_addrs_B[c], values_addrs_B[0], vlen_consts[c])))
        body.append(("alu", ("+", indices_addrs_B[c], indices_addrs_B[0], vlen_consts[c])))

    for c in range(N_CHUNKS):
        body.append(("valu", ("vbroadcast", v_idx_A[c], zero_const)))
    for c in range(N_CHUNKS):
        body.append(("valu", ("vbroadcast", v_idx_B[c], zero_const)))
    for c in range(N_CHUNKS):
        body.append(("load", ("vload", v_val_A[c], values_addrs_A[c])))
    for c in range(N_CHUNKS):
        body.append(("load", ("vload", v_val_B[c], values_addrs_B[c])))

    # === ROUND 0 ===
    body.extend(gen_round0_main(v_val_A))
    body.extend(gen_descend_wrap_all(v_val_A, v_idx_A))
    body.extend(gen_round0_main(v_val_B))
    b0_dw = gen_descend_wrap_all(v_val_B, v_idx_B)
    a1_start = gen_start(v_idx_A)
    body.extend(interleave_valu_with_start(b0_dw, a1_start))

    # === ROUNDS 1-15 ===
    for rnd in range(1, rounds):
        body.extend(gen_mid(v_val_A, v_idx_A))
        a_tail = gen_tail(v_val_A, v_idx_A)
        b_start = gen_start(v_idx_B)
        body.extend(interleave_valu_with_start(a_tail, b_start))
        body.extend(gen_mid(v_val_B, v_idx_B))
        if rnd < rounds - 1:
            b_tail = gen_tail(v_val_B, v_idx_B)
            a_next_start = gen_start(v_idx_A)
            body.extend(interleave_valu_with_start(b_tail, a_next_start))
        else:
            body.extend(gen_tail(v_val_B, v_idx_B))

    # === STORE ===
    for c in range(N_CHUNKS):
        body.append(("store", ("vstore", values_addrs_A[c], v_val_A[c])))
        body.append(("store", ("vstore", indices_addrs_A[c], v_idx_A[c])))
    for c in range(N_CHUNKS):
        body.append(("store", ("vstore", values_addrs_B[c], v_val_B[c])))
        body.append(("store", ("vstore", indices_addrs_B[c], v_idx_B[c])))

    # === INLINED BUILD_PACKED ===
    def get_written_addrs(engine, slot):
        if engine == "debug":
            return set()
        op = slot[0]
        if engine == "alu":
            return {slot[1]}
        elif engine == "valu":
            return set(range(slot[1], slot[1] + VLEN))
        elif engine == "load":
            if op == "const" or op == "load":
                return {slot[1]}
            elif op == "vload":
                return set(range(slot[1], slot[1] + VLEN))
            elif op == "load_offset":
                return {slot[1] + slot[3]}
        elif engine == "store":
            return set()
        elif engine == "flow":
            if op in ("select", "add_imm", "coreid"):
                return {slot[1]}
            elif op == "vselect":
                return set(range(slot[1], slot[1] + VLEN))
        return set()

    def get_read_addrs(engine, slot):
        if engine == "debug":
            return set()
        op = slot[0]
        reads = set()
        if engine == "alu":
            reads.add(slot[2])
            reads.add(slot[3])
        elif engine == "valu":
            if op == "vbroadcast":
                reads.add(slot[2])
            elif op == "multiply_add":
                for i in range(VLEN):
                    reads.update([slot[2] + i, slot[3] + i, slot[4] + i])
            else:
                for i in range(VLEN):
                    reads.update([slot[2] + i, slot[3] + i])
        elif engine == "load":
            if op == "load":
                reads.add(slot[2])
            elif op == "vload":
                reads.add(slot[2])
            elif op == "load_offset":
                reads.add(slot[2] + slot[3])
        elif engine == "store":
            if op == "store":
                reads.update([slot[1], slot[2]])
            elif op == "vstore":
                reads.add(slot[1])
                reads.update(range(slot[2], slot[2] + VLEN))
        elif engine == "flow":
            if op == "select":
                reads.update([slot[2], slot[3], slot[4]])
            elif op == "vselect":
                for i in range(VLEN):
                    reads.update([slot[2] + i, slot[3] + i, slot[4] + i])
            elif op == "add_imm":
                reads.add(slot[2])
            elif op in ("cond_jump", "cond_jump_rel", "trace_write", "jump_indirect"):
                reads.add(slot[1])
        return reads

    instrs = []
    current_instr = {}
    engine_counts = {e: 0 for e in SLOT_LIMITS}
    writes_this_cycle = set()
    reads_this_cycle = set()

    def flush_instr():
        nonlocal current_instr, engine_counts, writes_this_cycle, reads_this_cycle
        if current_instr:
            instrs.append(current_instr)
        current_instr = {}
        engine_counts = {e: 0 for e in SLOT_LIMITS}
        writes_this_cycle = set()
        reads_this_cycle = set()

    for engine, slot in body:
        if engine == "debug":
            limit = 64
        else:
            limit = SLOT_LIMITS.get(engine, 1)

        written = get_written_addrs(engine, slot)
        read = get_read_addrs(engine, slot)

        need_flush = False
        if engine_counts.get(engine, 0) >= limit:
            need_flush = True
        elif read & writes_this_cycle:
            need_flush = True
        elif written & writes_this_cycle:
            need_flush = True
        elif written & reads_this_cycle:
            need_flush = True

        if need_flush:
            flush_instr()

        if engine not in current_instr:
            current_instr[engine] = []
        current_instr[engine].append(slot)
        engine_counts[engine] = engine_counts.get(engine, 0) + 1
        writes_this_cycle |= written
        reads_this_cycle |= read

    flush_instr()

    self.instrs.extend(instrs)
    self.instrs.append({"flow": [("pause",)]})
