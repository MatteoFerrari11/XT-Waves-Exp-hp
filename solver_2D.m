function U = solver_2D(D_t,C_t,M_x,B_x,F)

%Algorithm 1 of the paper in 2D: solves (D_t kron M + C_t kron B) U(:) = F(:),
% with M = M_x kron M_x and B = B_x kron M_x + M_x kron B_x.
% The systems with M + R_t(k,k) B are solved by diagonalization of the 1D
% matrices: B_x V = M_x V Lambda, V' M_x V = I
%
%input:
% D_t, C_t --> temporal matrices
%
% M_x, B_x --> 1D spatial matrices
%
% F --> right-hand side (siz_x^2 x siz_t)
%
%output:
% U --> coefficients of the discrete solution (siz_x^2 x siz_t)

D_t = full(D_t);
C_t = full(C_t);
n = size(M_x,1);

[V,Lambda] = eig(full(B_x),full(M_x));
V = V./sqrt(diag(V'*M_x*V))';
lambda = diag(Lambda) + diag(Lambda)';

[Q_t,R_t] = schur(D_t\C_t,'complex');

Y = (F/D_t.')*conj(Q_t);

Z = zeros(size(Y));
for k = size(Y,2) : -1 : 1
    Z_R = reshape(Z(:,k+1:end)*R_t(k,k+1:end).',n,n);
    rhs = reshape(Y(:,k),n,n) - B_x*Z_R*M_x - M_x*Z_R*B_x;
    Z_k = V*((V'*rhs*V)./(1 + R_t(k,k)*lambda))*V';
    Z(:,k) = Z_k(:);
end

U = real(Z*Q_t.');
