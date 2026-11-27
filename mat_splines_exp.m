function K = mat_splines_exp(Nt,p,r,k1,k2,knots,T)

%input:
% Nt --> number of time intervals
%
% p --> degree of the splines
%
% r --> regularity of the splines
%
% (k1,k2) --> number of derivative in the matrix we want to compute
% i.e. we have
% K[i,j] = (\partial_t^{k_1} \phi_j^p, \partial_t^{k_2} \phi_i^p exp(-./T))_{L^2(0,T)}
%
% knots --> set of knots for the definition of the basis functions
%
% T --> final time

%output: the sparse matrix K \in R^{(Nt(p-r)+r+1) \times (Nt(p-r)+r+1)} with entries
% K[i,j] = (dt^{k_1} \phi_j^p, dt^{k_2} \phi_i^p exp(-./T))_{L^2(0,T)}
% with \phi_i^p and \phi_j^p basis functions of the space of splines
% with regularity r and degree p

t = ((0:Nt)/Nt)*T;
siz = Nt*(p-r)+r+1;
K = sparse(siz,siz);

Nq = p+10; %for the quadrature rules

for k = 1 : Nt
    [xs,ws] = lgwt(Nq,t(k),t(k+1));
    ind = (k-1)*(p-r)+1 : (k-1)*(p-r)+p+1; % basis functions not vanishing in (t(k),t(k+1))
    phi_1 = zeros(Nq,p+1);
    phi_2 = zeros(Nq,p+1);
    for jj = 1 : p+1
        for iii = 1 : Nq
            phi_1(iii,jj) = sp_and_der(p,knots,ind(jj)-1,xs(iii),k1);
            phi_2(iii,jj) = sp_and_der(p,knots,ind(jj)-1,xs(iii),k2);
        end
    end
    K(ind,ind) = K(ind,ind) + phi_2'*(phi_1.*ws.*exp(-xs/T));
end
