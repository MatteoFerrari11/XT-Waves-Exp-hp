function K = mat_splines(Nt,p,r,k1,k2,knots,T1,T2)

%input:
% Nt --> number of intervals
%
% p --> degree of the splines
%
% r --> regularity of the splines
%
% (k1,k2) --> number of derivative in the matrix we want to compute
% i.e. we have
% K[i,j] = (\partial^{k_1} \phi_j^p, \partial^{k_2} \phi_i^p)_{L^2(T1,T2)}
%
% knots --> set of knots for the definition of the basis functions
%
% T1,T2 --> interval [T1,T2]

%output: the matrix K \in R^{(Nt(p-r)+r+1) \times (Nt(p-r)+r+1)} with entries
% K[i,j] = (dt^{k_1} \phi_j^p, dt^{k_2} \phi_i^p)_{L^2(T1,T2)}
% with \phi_i^p and \phi_j^p basis functions of the space of splines
% with regularity r and degree p

t = T1 + ((0:Nt)/Nt)*(T2-T1);
siz = Nt*(p-r)+r+1;
K = zeros(siz,siz);

Nq = p+2; %for the quadrature rules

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
    K(ind,ind) = K(ind,ind) + phi_2'*(phi_1.*ws);
end
