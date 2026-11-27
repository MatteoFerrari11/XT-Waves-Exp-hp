function U = solver(D_t,C_t,M_x,B_x,F)

%Algorithm 1 of the paper: solves (D_t kron M_x + C_t kron B_x) U(:) = F(:)
%
%input:
% D_t, C_t --> temporal matrices
%
% M_x, B_x --> spatial matrices
%
% F --> right-hand side (siz_x x siz_t)
%
%output:
% U --> coefficients of the discrete solution (siz_x x siz_t)

D_t = full(D_t);
C_t = full(C_t);

[Q_t,R_t] = schur(D_t\C_t,'complex');

Y = (F/D_t.')*conj(Q_t);

Z = zeros(size(Y));
for k = size(Y,2) : -1 : 1
    rhs = Y(:,k) - B_x*(Z(:,k+1:end)*R_t(k,k+1:end).');
    Z(:,k) = (M_x + R_t(k,k)*B_x) \ rhs;
end

U = real(Z*Q_t.');
