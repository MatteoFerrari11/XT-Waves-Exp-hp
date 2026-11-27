function Phi = eval_splines(p,knots,x,k)

%input:
% p --> degree of the splines
%
% knots --> set of knots for the definition of the basis functions
%
% x --> evaluation points (different from the knots)
%
% k --> number of derivative
%
%output: the sparse matrix Phi with entries
% Phi[i,j] = d^k \phi_j^p(x(i))

siz = length(knots)-p-1;
rows = zeros(length(x)*(p+1),1);
cols = zeros(length(x)*(p+1),1);
vals = zeros(length(x)*(p+1),1);
cont = 0;

for i = 1 : length(x)
    s = find(knots <= x(i),1,'last');
    for j = s-p : s
        cont = cont + 1;
        rows(cont) = i;
        cols(cont) = j;
        vals(cont) = sp_and_der(p,knots,j-1,x(i),k);
    end
end

Phi = sparse(rows,cols,vals,length(x),siz);
