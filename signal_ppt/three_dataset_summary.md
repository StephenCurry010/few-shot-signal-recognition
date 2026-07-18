# Three-Dataset Experiment Summary

- Seed: 42
- Shot levels: 5, 20, 50, 100, 200, 500
- Train pool per class: 500
- Test per class: 200

## RadioML 2016.10a
- Classes: BPSK, QPSK, QAM16, AM-DSB, WBFM
- Input shape: (2, 128)
- Best shot: 500
- Best accuracy: 84.4%
- Best epoch: 13
- Top confusions:
  - AM-DSB -> WBFM: 110
  - WBFM -> AM-DSB: 39
  - QPSK -> QAM16: 2

## RadioML 2018.01A SNR30
- Classes: BPSK, QPSK, 16QAM, AM-DSB-WC, FM
- Input shape: (1, 1024)
- Best shot: 500
- Best accuracy: 94.4%
- Best epoch: 10
- Top confusions:
  - QPSK -> 16QAM: 26
  - QPSK -> BPSK: 13
  - 16QAM -> QPSK: 9

## TorchSig Synthetic
- Classes: bpsk, qpsk, 16qam, am-dsb, fm
- Input shape: (2, 1024)
- Best shot: 500
- Best accuracy: 97.7%
- Best epoch: 15
- Top confusions:
  - am-dsb -> 16qam: 13
  - qpsk -> 16qam: 4
  - am-dsb -> fm: 3
