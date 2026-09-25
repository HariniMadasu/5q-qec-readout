"""
Experiment A: Ideal QEC Baseline & Stabilizer Circuit Verification.

Tests:
1. Preparation of logical states |0_L>, |1_L>, |+_L>, |-_L>, and arbitrary superposition.
2. 9-qubit ancilla stabilizer extraction circuit across all 15 single-qubit Pauli errors and Identity.
3. Ideal syndrome extraction and LUT decoding.
4. Error recovery and logical state fidelity verification.
"""

import numpy as np
from typing import Dict, List, Any
from qec.stabilizers import STABILIZERS, LOGICAL_X, LOGICAL_Z
from qec.encoder import (
    get_logical_zero_statevector,
    get_logical_one_statevector,
    get_plus_logical_statevector,
    get_arbitrary_logical_statevector,
)
from qec.errors import ALL_SINGLE_QUBIT_ERRORS, apply_error_to_statevector
from qec.syndrome import extract_syndrome_projective, measure_syndrome_with_ancillas_9q
from qec.decoder import LookupTableDecoder, compute_state_fidelity
from experiments.circuit_verification import run_circuit_verification_experiment


def run_baseline_experiment(verbose: bool = True) -> Dict[str, Any]:
    """
    Run baseline verification across all 15 single-qubit Pauli errors and superpositions.
    """
    # First run the dedicated 16-error circuit verification table
    circ_results = run_circuit_verification_experiment(verbose=verbose)

    decoder = LookupTableDecoder(calibrate_dynamically=False)
    results = []
    
    # Test on multiple initial logical states
    test_states = [
        ("|0_L>", get_logical_zero_statevector()),
        ("|1_L>", get_logical_one_statevector()),
        ("|+_L>", get_plus_logical_statevector()),
        ("|psi_L>", get_arbitrary_logical_statevector(0.6, 0.8j)),
    ]

    all_passed = circ_results["all_matched"]
    
    for state_name, target_sv in test_states:
        for p_type, q_idx in ALL_SINGLE_QUBIT_ERRORS:
            err_label = "No Error (I)" if p_type == "I" else f"{p_type}_{q_idx + 1}"
            
            # 1. Apply error
            corrupted_sv = apply_error_to_statevector(target_sv, p_type, q_idx)
            
            # 2. Extract syndrome via 9-qubit ancilla circuit
            syndrome, collapsed_sv, _ = measure_syndrome_with_ancillas_9q(corrupted_sv)
            syn_str = "".join(str(b) for b in syndrome)
            
            # 3. Decode & Correct
            corrected_sv, (rec_p, rec_q) = decoder.correct_statevector(collapsed_sv, syndrome)
            rec_label = "I" if rec_p == "I" else f"{rec_p}_{rec_q + 1}"
            
            # 4. Compute fidelity with target
            fid = compute_state_fidelity(target_sv, corrected_sv)
            is_corrected = (fid > 0.9999)
            
            if not is_corrected:
                all_passed = False
                
            results.append({
                "state": state_name,
                "error": err_label,
                "syndrome": syn_str,
                "decoded_correction": rec_label,
                "fidelity": fid,
                "corrected": is_corrected,
            })

    if verbose:
        print("\n" + "=" * 75)
        print("  STAGE 1-5: MULTI-STATE LOGICAL SUPERPOSITION RECOVERY")
        print("=" * 75)
        print(f"{'State':<9} | {'Injected Error':<16} | {'Syndrome':<10} | {'Correction':<12} | {'Fidelity':<10} | {'Status'}")
        print("-" * 75)
        for r in results[:16]:  # Display |0_L>
            status = "PASS [OK]" if r["corrected"] else "FAIL [X]"
            print(f"{r['state']:<9} | {r['error']:<16} | {r['syndrome']:<10} | {r['decoded_correction']:<12} | {r['fidelity']:<10.4f} | {status}")
        print("-" * 75)
        total_tests = len(results)
        passed_tests = sum(1 for r in results if r["corrected"])
        print(f"Summary: {passed_tests}/{total_tests} configurations corrected (Success Rate: {passed_tests/total_tests*100:.1f}%).\n")

    return {
        "all_passed": all_passed,
        "circuit_verification": circ_results,
        "total_tests": len(results),
        "passed_tests": sum(1 for r in results if r["corrected"]),
        "table": results,
    }


if __name__ == "__main__":
    run_baseline_experiment(verbose=True)
