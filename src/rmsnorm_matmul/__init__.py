"""Fused RMSNorm + matmul for AWS Trainium, written in NKI.

reference  NumPy ground truth (runs anywhere)
shapes     test and benchmark problem sizes
roofline   hardware ceilings and the HBM traffic model
kernels    the NKI kernels (need the `nki` package, Linux x86_64)
"""
