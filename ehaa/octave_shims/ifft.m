% ifft with MATLAB's 'symmetric' / 'nonsymmetric' flag, for COVAREP under Octave.
% 'symmetric' (as in MATLAB): use only the first half of each spectrum, treat it as
% conjugate symmetric, and return a real result. Every other call goes to the builtin.
function x = ifft(varargin)
  if nargin < 2 || ~ischar(varargin{end})
    x = builtin('ifft', varargin{:});
    return
  end
  flag = lower(varargin{end});
  args = varargin(1:end-1);
  if strcmp(flag, 'nonsymmetric')
    x = builtin('ifft', args{:});
    return
  elseif ~strcmp(flag, 'symmetric')
    error('ifft: unknown option ''%s''', flag);
  end

  Y = args{1};
  if numel(args) >= 3 && ~isempty(args{3})
    dim = args{3};
  else
    dim = find(size(Y) ~= 1, 1);
    if isempty(dim), dim = 1; end
  end
  if numel(args) >= 2 && ~isempty(args{2})
    n = args{2};
  else
    n = size(Y, dim);
  end

  nd = max(ndims(Y), dim);
  perm = [dim, setdiff(1:nd, dim)];
  Yp = permute(Y, perm);
  sz = size(Yp);
  Yp = reshape(Yp, sz(1), []);
  if sz(1) < n
    Yp(end+1:n, :) = 0;              % zero-pad like ifft(Y, n)
  else
    Yp = Yp(1:n, :);                 % truncate like ifft(Y, n)
  end
  k = (floor(n/2) + 2):n;
  Yp(k, :) = conj(Yp(n - k + 2, :)); % mirror the first half
  Yp(1, :) = real(Yp(1, :));
  if mod(n, 2) == 0
    Yp(n/2 + 1, :) = real(Yp(n/2 + 1, :));
  end
  x = real(builtin('ifft', Yp, [], 1));
  sz(1) = n;
  x = ipermute(reshape(x, sz), perm);
end
