for repeat in {1..100}; do
    qsub -v "N_VALUES=32 64 128 256 512 1024,N_REPEATS=100" run_greedy_rrg_dariah.pbs
done
