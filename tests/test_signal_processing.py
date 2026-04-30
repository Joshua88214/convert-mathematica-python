"""tests/test_signal_processing.py"""
import numpy as np
import pytest
from mathematica_to_python.core.signal_processing import (
    fourier,
    inverse_fourier,
    list_convolve,
    lowpass_filter,
    highpass_filter,
    bandpass_filter,
    periodogram,
    peak_detect,
    correlate,
    autocorrelation,
    real_fft,
)


def test_fourier_inverse_roundtrip():
    """InverseFourier[Fourier[data]] == data"""
    data = [1.0, 2.0, 3.0, 4.0]
    recovered = inverse_fourier(fourier(data))
    np.testing.assert_allclose(recovered.real, data, atol=1e-12)


def test_fourier_dc():
    """DC component of Fourier transform = mean * sqrt(n)"""
    data = [1.0, 1.0, 1.0, 1.0]
    result = fourier(data)
    # Mathematica normalized: first element = sum / sqrt(n)
    expected_dc = sum(data) / np.sqrt(len(data))
    assert abs(result[0] - expected_dc) < 1e-12


def test_fourier_length_preserved():
    data = np.random.randn(128)
    result = fourier(data)
    assert len(result) == 128


def test_real_fft_single_tone():
    """A pure sine wave should show a single dominant frequency bin."""
    n = 1024
    fs = 1000.0
    f0 = 100.0  # Hz
    t = np.arange(n) / fs
    signal = np.sin(2 * np.pi * f0 * t)

    freqs, mags = real_fft(signal)
    peak_idx = np.argmax(mags)
    peak_freq = freqs[peak_idx] * fs
    assert abs(peak_freq - f0) < 5.0  # within 5 Hz


def test_list_convolve_identity():
    """Convolving with [1] returns the original (with padding)."""
    data = [1.0, 2.0, 3.0]
    result = list_convolve([1], data)
    np.testing.assert_allclose(result, data, atol=1e-12)


def test_list_convolve_sum():
    """Convolving [1,1,1] with [1,2,3,4,5] gives sliding sums."""
    result = list_convolve([1, 1, 1], [1, 2, 3, 4, 5])
    # Full convolution; interior values are sliding sums of 3
    assert result[2] == pytest.approx(6.0)  # 1+2+3
    assert result[4] == pytest.approx(12.0)  # 3+4+5


def test_lowpass_filter_passes_dc():
    """A DC signal should pass through a lowpass filter unchanged."""
    dc = np.ones(1000)
    filtered = lowpass_filter(dc, cutoff_hz=50, sample_rate=1000, order=4)
    np.testing.assert_allclose(filtered, dc, atol=1e-6)


def test_lowpass_filter_blocks_high_freq():
    """A high-frequency sine should be heavily attenuated by lowpass filter."""
    n = 4000
    fs = 1000.0
    t = np.arange(n) / fs
    high_freq_signal = np.sin(2 * np.pi * 400 * t)  # 400 Hz
    filtered = lowpass_filter(high_freq_signal, cutoff_hz=50, sample_rate=fs)
    assert np.std(filtered) < 0.05  # nearly zero after filtering


def test_periodogram_returns_correct_length():
    data = np.random.randn(512)
    freqs, psd = periodogram(data, sample_rate=1.0)
    assert len(freqs) == len(psd)
    assert freqs[0] == 0.0


def test_peak_detect_simple():
    data = [0, 1, 0, 2, 0, 3, 0]
    peaks = peak_detect(data)
    np.testing.assert_array_equal(peaks, [1, 3, 5])


def test_peak_detect_with_height():
    data = [0, 1, 0, 3, 0, 2, 0]
    peaks = peak_detect(data, min_height=1.5)
    assert 3 in peaks and 5 in peaks
    assert 1 not in peaks


def test_correlate_self_peak():
    """Auto-correlation peak should be at the center (zero lag)."""
    data = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    result = correlate(data, data)
    center = len(result) // 2
    assert result[center] == max(result)


def test_autocorrelation_normalized():
    """Normalized autocorrelation at zero-lag should be 1."""
    data = np.random.randn(100)
    ac = autocorrelation(data, normalize=True)
    center = len(ac) // 2
    assert abs(ac[center] - 1.0) < 1e-10
