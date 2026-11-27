function B = bump(s,a,b,kappa,sigma,k)

%Gevrey bump B_sigma(s;a,b,kappa) = exp(eta(s)) on (a,b), 0 otherwise,
% eta(s) = -kappa^sigma*((s-a)^(-sigma)+(b-s)^(-sigma)).
% B is Gevrey of index 1+1/sigma (sharp)
%
%input:
% s --> evaluation points
%
% (a,b) --> support of the bump
%
% kappa --> length scale
%
% sigma --> parameter of the bump
%
% k --> number of derivative (0, 1, 2)
%
%output:
% B --> the evaluation of the k-th derivative of B_sigma(.;a,b,kappa) in s

B = zeros(size(s));
in = (s > a) & (s < b);
x = s(in)-a;
y = b-s(in);
ks = kappa^sigma;
eta = -ks*(x.^(-sigma)+y.^(-sigma));
E = exp(eta);
E(eta < -700) = 0; % below realmin: avoids Inf*0 in the derivatives
switch k
    case 0
        B(in) = E;
    case 1
        d_eta = sigma*ks*(x.^(-sigma-1)-y.^(-sigma-1));
        B(in) = d_eta.*E;
    case 2
        d_eta = sigma*ks*(x.^(-sigma-1)-y.^(-sigma-1));
        dd_eta = -sigma*(sigma+1)*ks*(x.^(-sigma-2)+y.^(-sigma-2));
        B(in) = (dd_eta+d_eta.^2).*E;
end
B(isnan(B)) = 0;
