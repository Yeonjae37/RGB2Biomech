function [b, a] = butter(n, Wn, ftype)
% Low-pass digital Butterworth, for MATLAB installs without the Signal Processing Toolbox.
% Same result as butter(n, Wn, 'low'): analog prototype, prewarped bilinear transform, unit DC gain.
if nargin > 2 && ~strcmpi(ftype, 'low')
    error('butter shim: only low-pass is implemented');
end
fs = 2;
u = 2 * fs * tan(pi * Wn / fs);
p = u * exp(1i * pi * (2 * (1:n) + n - 1) / (2 * n));
a = real(poly((1 + p / (2 * fs)) ./ (1 - p / (2 * fs))));
b = real(poly(-ones(1, n)));
b = b * sum(a) / sum(b);
end
