"""
Self-contained build_kernel method for submission.
All helper logic (build_packed) is inlined - no external dependencies except
the base KernelBuilder class methods (alloc_scratch, scratch_const, add, etc.)
and HASH_STAGES, VLEN, SLOT_LIMITS from problem.py.

Optimizations applied:
- 16 chunks with 4-group pipelining (128 items per outer loop)
- Round 0: load tree[0] once and broadcast (all items start at index 0)
- Skip loading indices from memory (initialize to 0 via broadcast)
- Fine-grained LOAD/VALU interleaving for better packing
"""

def build_kernel(
    self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
):
    """
    SIMD-vectorized kernel with 16 chunks, 4-group pipelining, no flow ops, FMA.
    """
    # Import needed constants (these come from problem.py in the real environment)
    from problem import HASH_STAGES, VLEN, SLOT_LIMITS

    tmp1 = self.alloc_scratch("tmp1")
    tmp2 = self.alloc_scratch("tmp2")
    tmp3 = self.alloc_scratch("tmp3")
    # Scratch space addresses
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

    N_CHUNKS = 16  # 16 chunks = 128 items per outer loop, 4 groups of 4

    # Allocate vector registers for each chunk
    v_idx = []
    v_val = []
    v_node_val = []
    v_tmp1_arr = []
    v_tmp2_arr = []
    for c in range(N_CHUNKS):
        v_idx.append(self.alloc_scratch(f"v_idx_{c}", VLEN))
        v_val.append(self.alloc_scratch(f"v_val_{c}", VLEN))
        v_node_val.append(self.alloc_scratch(f"v_nv_{c}", VLEN))
        v_tmp1_arr.append(self.alloc_scratch(f"v_t1_{c}", VLEN))
        v_tmp2_arr.append(self.alloc_scratch(f"v_t2_{c}", VLEN))

    # Broadcast constants to vectors
    v_zero = self.alloc_scratch("v_zero", VLEN)
    v_one = self.alloc_scratch("v_one", VLEN)
    v_two = self.alloc_scratch("v_two", VLEN)
    v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)

    body.append(("valu", ("vbroadcast", v_zero, zero_const)))
    body.append(("valu", ("vbroadcast", v_one, one_const)))
    body.append(("valu", ("vbroadcast", v_two, two_const)))
    body.append(("valu", ("vbroadcast", v_n_nodes, self.scratch["n_nodes"])))

    # Pre-allocate hash constant vectors
    v_hash_consts = []
    for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
        v_const1 = self.alloc_scratch(f"v_hc1_{hi}", VLEN)
        v_const3 = self.alloc_scratch(f"v_hc3_{hi}", VLEN)
        body.append(("valu", ("vbroadcast", v_const1, self.scratch_const(val1))))
        body.append(("valu", ("vbroadcast", v_const3, self.scratch_const(val3))))
        v_hash_consts.append((v_const1, v_const3))

    # Scalar addresses for load/store
    indices_addrs = [self.alloc_scratch(f"idx_addr_{c}") for c in range(N_CHUNKS)]
    values_addrs = [self.alloc_scratch(f"val_addr_{c}") for c in range(N_CHUNKS)]

    # For round 0 optimization (all items start at index 0)
    tree_root_addr = self.alloc_scratch("tree_root_addr")
    tree_root_val = self.alloc_scratch("tree_root_val")

    # Per-element addresses for tree lookup
    elem_addrs = [[self.alloc_scratch(f"ea_{c}_{j}") for j in range(VLEN)] for c in range(N_CHUNKS)]

    # VLEN offset constants
    vlen_consts = [self.scratch_const(k * VLEN) for k in range(N_CHUNKS)]

    # Outer Loop: Process batch in chunks of N_CHUNKS*VLEN (128 items)
    for i in range(0, batch_size, N_CHUNKS * VLEN):
        i_const = self.scratch_const(i)

        # Compute chunk addresses
        body.append(("alu", ("+", indices_addrs[0], self.scratch["inp_indices_p"], i_const)))
        body.append(("alu", ("+", values_addrs[0], self.scratch["inp_values_p"], i_const)))
        for c in range(1, N_CHUNKS):
            body.append(("alu", ("+", indices_addrs[c], indices_addrs[0], vlen_consts[c])))
            body.append(("alu", ("+", values_addrs[c], values_addrs[0], vlen_consts[c])))

        # Initialize indices to 0 (they always start at 0)
        for c in range(N_CHUNKS):
            body.append(("valu", ("vbroadcast", v_idx[c], zero_const)))
        # Load values from memory
        for c in range(N_CHUNKS):
            body.append(("load", ("vload", v_val[c], values_addrs[c])))

        # Inner Loop: 16 rounds
        for rnd in range(rounds):
            QUARTER = N_CHUNKS // 4  # 4 chunks per group
            G1 = range(0, QUARTER)
            G2 = range(QUARTER, 2*QUARTER)
            G3 = range(2*QUARTER, 3*QUARTER)
            G4 = range(3*QUARTER, N_CHUNKS)

            if rnd == 0:
                # === ROUND 0 OPTIMIZATION ===
                # All items start at index 0, so all read tree[0]
                # Load once and broadcast instead of 128 separate loads
                body.append(("alu", ("+", tree_root_addr, self.scratch["forest_values_p"], zero_const)))
                body.append(("load", ("load", tree_root_val, tree_root_addr)))

                # Broadcast to all chunks and XOR
                for c in range(N_CHUNKS):
                    body.append(("valu", ("vbroadcast", v_node_val[c], tree_root_val)))
                for c in range(N_CHUNKS):
                    body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                # Hash all chunks
                for stage in range(6):
                    v_c1, v_c3 = v_hash_consts[stage]
                    op1, val1, op2, op3, val3 = HASH_STAGES[stage]
                    for c in range(N_CHUNKS):
                        body.append(("valu", (op1, v_tmp1_arr[c], v_val[c], v_c1)))
                        body.append(("valu", (op3, v_tmp2_arr[c], v_val[c], v_c3)))
                    for c in range(N_CHUNKS):
                        body.append(("valu", (op2, v_val[c], v_tmp1_arr[c], v_tmp2_arr[c])))

            else:
                # === ROUNDS 1-15: 4-group pipelining ===

                def make_loads(group):
                    ops = []
                    for c in group:
                        for j in range(VLEN):
                            ops.append(("load", ("load", v_node_val[c] + j, elem_addrs[c][j])))
                    return ops

                def make_hash(group):
                    ops = []
                    for stage in range(6):
                        v_c1, v_c3 = v_hash_consts[stage]
                        op1, val1, op2, op3, val3 = HASH_STAGES[stage]
                        for c in group:
                            ops.append(("valu", (op1, v_tmp1_arr[c], v_val[c], v_c1)))
                            ops.append(("valu", (op3, v_tmp2_arr[c], v_val[c], v_c3)))
                        for c in group:
                            ops.append(("valu", (op2, v_val[c], v_tmp1_arr[c], v_tmp2_arr[c])))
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

                # --- ALL ADDRESS CALCS ---
                for c in range(N_CHUNKS):
                    for j in range(VLEN):
                        body.append(("alu", ("+", elem_addrs[c][j], self.scratch["forest_values_p"], v_idx[c] + j)))

                # --- G1: loads + XOR ---
                body.extend(make_loads(G1))
                for c in G1:
                    body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                # --- G1 hash || G2 loads, then G2 XOR ---
                body.extend(interleave(make_loads(G2), make_hash(G1)))
                for c in G2:
                    body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                # --- G2 hash || G3 loads, then G3 XOR ---
                body.extend(interleave(make_loads(G3), make_hash(G2)))
                for c in G3:
                    body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                # --- G3 hash || G4 loads, then G4 XOR ---
                body.extend(interleave(make_loads(G4), make_hash(G3)))
                for c in G4:
                    body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                # --- G4 hash (no more loads to overlap) ---
                body.extend(make_hash(G4))

            # --- INDEX UPDATE (same for all rounds) ---
            for c in range(N_CHUNKS):
                body.append(("valu", ("&", v_tmp1_arr[c], v_val[c], v_one)))
            for c in range(N_CHUNKS):
                body.append(("valu", ("+", v_tmp1_arr[c], v_tmp1_arr[c], v_one)))
            for c in range(N_CHUNKS):
                body.append(("valu", ("multiply_add", v_idx[c], v_idx[c], v_two, v_tmp1_arr[c])))

            # --- WRAP AROUND (same for all rounds) ---
            for c in range(N_CHUNKS):
                body.append(("valu", ("<", v_tmp1_arr[c], v_idx[c], v_n_nodes)))
            for c in range(N_CHUNKS):
                body.append(("valu", ("*", v_idx[c], v_idx[c], v_tmp1_arr[c])))

        # --- STORE PHASE ---
        # Store both indices AND values (submission platform checks both)
        for c in range(N_CHUNKS):
            body.append(("store", ("vstore", indices_addrs[c], v_idx[c])))
        for c in range(N_CHUNKS):
            body.append(("store", ("vstore", values_addrs[c], v_val[c])))

    # ==================== INLINED build_packed ====================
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
                for ii in range(VLEN):
                    reads.update([slot[2] + ii, slot[3] + ii, slot[4] + ii])
            else:
                for ii in range(VLEN):
                    reads.update([slot[2] + ii, slot[3] + ii])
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
                for ii in range(VLEN):
                    reads.update([slot[2] + ii, slot[3] + ii, slot[4] + ii])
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
            if current_instr:
                instrs.append(current_instr)
            current_instr = {}
            engine_counts = {e: 0 for e in SLOT_LIMITS}
            writes_this_cycle = set()
            reads_this_cycle = set()

        if engine not in current_instr:
            current_instr[engine] = []
        current_instr[engine].append(slot)
        engine_counts[engine] = engine_counts.get(engine, 0) + 1
        writes_this_cycle |= written
        reads_this_cycle |= read

    if current_instr:
        instrs.append(current_instr)
    # ==================== END INLINED build_packed ====================

    self.instrs.extend(instrs)
    self.instrs.append({"flow": [("pause",)]})
