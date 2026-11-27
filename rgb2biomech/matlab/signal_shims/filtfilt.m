function y = filtfilt(b, a, x)
% Zero-phase filtering as the Signal Processing Toolbox filtfilt: odd reflection of 3*(nfilt-1) samples at each
% end and steady-state initial conditions.
L = max(numel(a), numel(b));
b = [b(:).' zeros(1, L - numel(b))] / a(1);
a = [a(:).' zeros(1, L - numel(a))] / a(1);
row = isrow(x);
x = x(:);
nfact = 3 * (L - 1);
if numel(x) <= nfact
    error('filtfilt shim: data must have more than %d samples', nfact);
end
A = [-a(2:L).', [eye(L - 2); zeros(1, L - 2)]];
zi = (eye(L - 1) - A) \ (b(2:L).' - a(2:L).' * b(1));
xt = [2 * x(1) - x(nfact + 1:-1:2); x; 2 * x(end) - x(end - 1:-1:end - nfact)];
y = filter(b, a, xt, zi * xt(1));
y = flipud(y);
y = filter(b, a, y, zi * y(1));
y = flipud(y);
y = y(nfact + 1:end - nfact);
if row
    y = y.';
end
end
