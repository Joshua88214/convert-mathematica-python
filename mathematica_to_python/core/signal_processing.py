"""
core/signal_processing.py
==========================
Signal processing conversions — Mathematica → Python (NumPy / SciPy).

Mathematica Reference → Python Equivalent
------------------------------------------
Fourier[data]                 → numpy.fft.fft(data) / sqrt(n)
InverseFourier[data]          → numpy.fft.ifft(data) * sqrt(n)
FourierTransform[f, t, w]     → sympy.fourier_transform(f, t, w)
ListConvolve[ker, data]       → numpy.convolve / scipy.signal.convolve
LowpassFilter[data, fc]       → scipy.signal.butter + filtfilt
BandpassFilter[data, {f1,f2}] → scipy.signal.butter (btype='band')
Periodogram[data]             → scipy.signal.periodogram
SpectrogramArray[data]        → scipy.signal.spectrogram
PeakDetect[data]              → scipy.signal.find_peaks
Correlate[x, y]               → scipy.signal.correlate
Autocorrelation[data]         → numpy.correlate(data, data)
"""

from __future__ import annotations
import numpy as np
from scipy import signal, fft as scipy_fft
from typing import Sequence, Tuple, Optional, Union

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Discrete Fourier Transform — Mathematica: Fourier / InverseFourier
# ---------------------------------------------------------------------------

def fourier(data: ArrayLike, normalize: bool = True) -> np.ndarray:
    """
    Mathematica equivalent: Fourier[data]

    Mathematica uses 1/sqrt(n) normalization by default.
    Set normalize=False for unnormalized NumPy-style FFT.

    Example
    -------
    # Mathematica: Fourier[{1, 2, 3, 4}]
    >>> fourier([1, 2, 3, 4])
    """
    arr = np.array(data, dtype=complex)
    result = np.fft.fft(arr)
    if normalize:
        result /= np.sqrt(len(arr))
    return result


def inverse_fourier(data: ArrayLike, normalize: bool = True) -> np.ndarray:
    """
    Mathematica equivalent: InverseFourier[data]

    Mathematica uses sqrt(n) normalization on the inverse.

    Example
    -------
    # Mathematica: InverseFourier[Fourier[{1,2,3,4}]] == {1,2,3,4}
    >>> inverse_fourier(fourier([1, 2, 3, 4]))
    """
    arr = np.array(data, dtype=complex)
    result = np.fft.ifft(arr)
    if normalize:
        result *= np.sqrt(len(arr))
    return result


def fft_frequencies(n: int, sample_rate: float = 1.0) -> np.ndarray:
    """
    Returns the frequency bins corresponding to Fourier[data].

    Mathematica equivalent: (implicit in FourierParameters)
    """
    return np.fft.fftfreq(n, d=1.0 / sample_rate)


def real_fft(data: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    FFT for real-valued signals, returning only positive frequencies.

    Returns
    -------
    (frequencies, magnitudes)
    """
    arr = np.array(data, dtype=float)
    n = len(arr)
    magnitudes = np.abs(np.fft.rfft(arr)) / n
    magnitudes[1:-1] *= 2  # double non-DC, non-Nyquist components
    freqs = np.fft.rfftfreq(n)
    return freqs, magnitudes


# ---------------------------------------------------------------------------
# Convolution — Mathematica: ListConvolve
# ---------------------------------------------------------------------------

def list_convolve(
    kernel: ArrayLike,
    data: ArrayLike,
    mode: str = "full",
) -> np.ndarray:
    """
    Mathematica equivalent: ListConvolve[kernel, data]

    mode: 'full' (default), 'same', 'valid'
    Note: Mathematica wraps/pads differently; 'same' is closest in most cases.

    Example
    -------
    # Mathematica: ListConvolve[{1, 2, 1}, {1, 2, 3, 4, 5}]
    >>> list_convolve([1, 2, 1], [1, 2, 3, 4, 5])
    """
    return np.convolve(np.array(data), np.array(kernel), mode=mode)


def convolve_2d(kernel: ArrayLike, data: ArrayLike, mode: str = "same") -> np.ndarray:
    """
    Mathematica equivalent: ListConvolve[kernel, data] for 2D arrays (e.g., images).
    """
    return signal.convolve2d(np.array(data), np.array(kernel), mode=mode)


# ---------------------------------------------------------------------------
# Filters — Mathematica: LowpassFilter, HighpassFilter, BandpassFilter
# ---------------------------------------------------------------------------

def _butter_filter(
    data: ArrayLike,
    cutoff: Union[float, Tuple[float, float]],
    sample_rate: float,
    btype: str,
    order: int = 4,
) -> np.ndarray:
    nyq = sample_rate / 2.0
    if isinstance(cutoff, (list, tuple)):
        norm_cutoff = [c / nyq for c in cutoff]
    else:
        norm_cutoff = cutoff / nyq
    b, a = signal.butter(order, norm_cutoff, btype=btype)
    return signal.filtfilt(b, a, np.array(data))


def lowpass_filter(
    data: ArrayLike,
    cutoff_hz: float,
    sample_rate: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """
    Mathematica equivalent: LowpassFilter[data, fc]

    Parameters
    ----------
    data        : input signal
    cutoff_hz   : cutoff frequency in Hz
    sample_rate : samples per second
    order       : Butterworth filter order

    Example
    -------
    >>> t = np.linspace(0, 1, 1000)
    >>> noisy = np.sin(2*np.pi*5*t) + 0.5*np.random.randn(1000)
    >>> filtered = lowpass_filter(noisy, cutoff_hz=10, sample_rate=1000)
    """
    return _butter_filter(data, cutoff_hz, sample_rate, btype="low", order=order)


def highpass_filter(
    data: ArrayLike,
    cutoff_hz: float,
    sample_rate: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Mathematica equivalent: HighpassFilter[data, fc]"""
    return _butter_filter(data, cutoff_hz, sample_rate, btype="high", order=order)


def bandpass_filter(
    data: ArrayLike,
    low_hz: float,
    high_hz: float,
    sample_rate: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Mathematica equivalent: BandpassFilter[data, {f1, f2}]"""
    return _butter_filter(data, (low_hz, high_hz), sample_rate, btype="band", order=order)


def bandstop_filter(
    data: ArrayLike,
    low_hz: float,
    high_hz: float,
    sample_rate: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Mathematica equivalent: BandstopFilter[data, {f1, f2}]"""
    return _butter_filter(data, (low_hz, high_hz), sample_rate, btype="bandstop", order=order)


# ---------------------------------------------------------------------------
# Periodogram / Spectrogram — Mathematica: Periodogram / SpectrogramArray
# ---------------------------------------------------------------------------

def periodogram(
    data: ArrayLike,
    sample_rate: float = 1.0,
    window: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: Periodogram[data]

    Returns
    -------
    (frequencies, power_spectral_density)
    """
    freqs, psd = signal.periodogram(
        np.array(data), fs=sample_rate, window=window, scaling="density"
    )
    return freqs, psd


def spectrogram(
    data: ArrayLike,
    sample_rate: float = 1.0,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mathematica equivalent: SpectrogramArray[data]

    Returns
    -------
    (frequencies, time_points, spectrogram_2d)
    """
    freqs, times, Sxx = signal.spectrogram(
        np.array(data), fs=sample_rate, nperseg=nperseg, noverlap=noverlap
    )
    return freqs, times, Sxx


# ---------------------------------------------------------------------------
# Peak detection — Mathematica: PeakDetect
# ---------------------------------------------------------------------------

def peak_detect(
    data: ArrayLike,
    min_height: Optional[float] = None,
    min_distance: Optional[int] = None,
    prominence: Optional[float] = None,
) -> np.ndarray:
    """
    Mathematica equivalent: PeakDetect[data]

    Returns indices of detected peaks.

    Example
    -------
    >>> data = [1, 3, 2, 5, 1, 4, 1]
    >>> peak_detect(data)
    array([1, 3, 5])
    """
    peaks, _ = signal.find_peaks(
        np.array(data),
        height=min_height,
        distance=min_distance,
        prominence=prominence,
    )
    return peaks


# ---------------------------------------------------------------------------
# Correlation — Mathematica: Correlate / Autocorrelation
# ---------------------------------------------------------------------------

def correlate(x: ArrayLike, y: ArrayLike, mode: str = "full") -> np.ndarray:
    """Mathematica equivalent: Correlate[x, y]"""
    return signal.correlate(np.array(x), np.array(y), mode=mode)


def autocorrelation(data: ArrayLike, normalize: bool = True) -> np.ndarray:
    """
    Mathematica equivalent: Autocorrelation[data]

    Returns the full autocorrelation sequence.
    """
    arr = np.array(data, dtype=float)
    result = signal.correlate(arr, arr, mode="full")
    if normalize:
        result /= result[len(arr) - 1]  # normalize by zero-lag
    return result


# ---------------------------------------------------------------------------
# Wavelet helpers (Discrete Wavelet Transform via PyWavelets if available)
# ---------------------------------------------------------------------------

def dwt(data: ArrayLike, wavelet: str = "db4", level: int = 1):
    """
    Mathematica equivalent: DiscreteWaveletTransform[data]

    Requires: pip install PyWavelets

    Returns list of (approximation, detail) coefficient arrays.
    """
    try:
        import pywt
    except ImportError as e:
        raise ImportError("Install PyWavelets: pip install PyWavelets") from e
    return pywt.wavedec(np.array(data), wavelet, level=level)
