function U = solver_eig(D_t,C_t,M_x,B_x,F)

%Solves M_x U D_t' + B_x U C_t' = F by diagonalization of the spatial
% matrices: with B_x V = M_x V Lambda, V' M_x V = I, and U = V W, each row
% of W solves the banded system (D_t + lambda_k C_t) W(k,:)' = (V' F)(k,:)'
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

[V,Lambda] = eig(full(B_x),full(M_x));
V = V./sqrt(diag(V'*M_x*V))';
lambda = diag(Lambda);

G = V'*F;
W = zeros(size(G));
for k = 1 : length(lambda)
    W(k,:) = ((D_t + lambda(k)*C_t) \ G(k,:).').';
end

U = V*W;
