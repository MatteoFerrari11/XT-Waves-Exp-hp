function F = load_vector(N,p,r,k,knots,L,f,T,N_sub,Nq)

%input:
% N --> number of intervals in (0,L)
%
% p --> degree of the splines
%
% r --> regularity of the splines
%
% k --> number of derivative on the basis functions
%
% knots --> set of knots for the definition of the basis functions
%
% L --> interval (0,L)
%
% f --> function handle
%
% T --> exponential weight exp(-./T) (T = Inf: no weight)
%
% N_sub, Nq --> each interval is split into N_sub subintervals with Nq
% quadrature points
%
%output: the vector F with entries
% F[i] = (f, d^k \phi_i^p exp(-./T))_{L^2(0,L)}

x = ((0:N)/N)*L;
siz = N*(p-r)+r+1;
F = zeros(siz,1);

for kk = 1 : N
    ind = (kk-1)*(p-r)+1 : (kk-1)*(p-r)+p+1; % basis functions not vanishing in (x(kk),x(kk+1))
    x_sub = linspace(x(kk),x(kk+1),N_sub+1);
    for i_sub = 1 : N_sub
        [xs,ws] = lgwt(Nq,x_sub(i_sub),x_sub(i_sub+1));
        phi = zeros(Nq,p+1);
        for jj = 1 : p+1
            for iii = 1 : Nq
                phi(iii,jj) = sp_and_der(p,knots,ind(jj)-1,xs(iii),k);
            end
        end
        F(ind) = F(ind) + phi'*(f(xs).*ws.*exp(-xs/T));
    end
end
