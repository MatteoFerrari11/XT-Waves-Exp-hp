function [W,beta] = beam_modes(x,K,k)

%L^2(0,1)-normalized eigenfunctions of the clamped beam
%
%     W'''' = beta^4 W in (0,1),   W = W' = 0 at x = 0 and x = 1,
%
% W_j(x) = cosh(b x) - cos(b x) - s_j (sinh(b x) - sin(b x)), b = beta_j,
% s_j = (cosh b - cos b)/(sinh b - sin b), with cos(beta_j) cosh(beta_j) = 1
%
%input:
% x --> evaluation points
%
% K --> number of modes
%
% k --> number of derivative (0, 1, 2)
%
%output:
% W --> matrix length(x) x K with the k-th derivatives of W_1,...,W_K
%
% beta --> beta_1,...,beta_K

x = x(:);
beta = zeros(1,K);
f = @(b) cos(b) - 1./cosh(b);
for j = 1 : K
    if j <= 12
        beta(j) = fzero(f,[(j+0.5)*pi-0.5 (j+0.5)*pi+0.5]);
    else
        beta(j) = (j+0.5)*pi;
    end
end

W = zeros(length(x),K);
for j = 1 : K
    b = beta(j);
    em = exp(-b);
    D = 1 - em^2 - 2*em*sin(b);
    s = (1 + em^2 - 2*em*cos(b))/D;
    P = cos(b) - sin(b) - em;
    R = (exp(b*(x-1)) - exp(-b*(x+1)))/D;
    S = (exp(b*(x-1)) + exp(-b*(x+1)))/D;
    e = exp(-b*x);
    switch k
        case 0
            W(:,j) = e - cos(b*x) + s*sin(b*x) + P*R;
        case 1
            W(:,j) = b*(-e + sin(b*x) + s*cos(b*x) + P*S);
        case 2
            W(:,j) = b^2*(e + cos(b*x) - s*sin(b*x) + P*R);
    end
end
