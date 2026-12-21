    /// Shared per-slab x86-64 cold IC thunks (populated by Wave 2A).
    #[derive(Clone, Copy, Default)]
    #[allow(dead_code)]
    pub(super) struct ColdThunkTable {
        pub(super) slab_base: usize,
        pub(super) get_prop_thunk: usize,
        pub(super) set_prop_thunk: usize,
        pub(super) call_miss_thunk: usize,
    }

    #[derive(Default)]
    pub(super) struct ColdThunkCache {
        pub(super) current: ColdThunkTable,
    }

    impl ColdThunkCache {
        #[inline]
        pub(super) fn ensure_for_slab(&mut self, _exec_mem: &mut ExecMem) -> ColdThunkTable {
            self.current
        }
    }
