function [W,B,obj_history,err_history] = fler_pin_enr(X,Y,C,lambda,tau,gamma,tol,max_iter)
% FLER_pin_ENR: FER(feature elimination)+LER(label_pair elimination)
[n,m]=size(X); Q=size(Y,2);
W = zeros(m,Q);
B = zeros(1,Q);
obj_history=[]; err_history=[];

%% index sets for elimination
F_tilde = false(m*Q,1);  % inactive feature mask
L_tilde = []; R_tilde = [];

for k_iter = 1:max_iter
    %% Step1 FER feature elimination rule (Theorem3)
    [F_tilde_new] = fer_rule(X,Y,W,B,C,lambda);
    F_tilde = F_tilde | F_tilde_new;

    %% Step2 LER label_pair elimination rule (Theorem4)
    [L_new,R_new] = ler_rule(X,Y,W,B,tau,gamma);
    L_tilde = union(L_tilde,L_new);
    R_tilde = union(R_tilde,R_new);

    %% mask zero out inactive features
    W(F_tilde(:)) = 0;

    %% solve reduced problem via SDCA
    [W_sub,B_sub,~,~] = pin_enr_sdca(X,Y,C,lambda,tau,gamma,tol,round(max_iter/4));
    W = W_sub; B = B_sub;

    %% objective
    fval = compute_pin_enr_obj(X,Y,W,B,C,lambda,tau,gamma);
    obj_history(end+1)=fval;
    if(k_iter>1)
        rel_err = abs(obj_history(end)-obj_history(end-1))/(1+abs(obj_history(end-1)));
    else
        rel_err=1.0;
    end
    err_history(end+1)=rel_err;

    if(mod(k_iter,5)==0)
        fprintf('FLER iter=%d obj=%.6f rel_err=%.4e, elim_feat=%d\n',...
            k_iter,fval,rel_err,sum(F_tilde));
    end
    if(rel_err < tol)
        fprintf('FLER_pin_ENR converged iter=%d rel_err=%.4e\n',k_iter,rel_err);
        break;
    end
end
end

%% FER safe feature elimination rule Theorem3
function mask = fer_rule(X,Y,W,B,C,lambda)
[m,Q]=size(W);
mask = false(m*Q,1);
ub_thresh = C*lambda;
for jq =1:m*Q
    j = mod(jq-1,m)+1;
    q_id = floor((jq-1)/m)+1;
    wj = W(j,q_id);
    ub = abs(wj)*1.05;
    if ub <= ub_thresh
        mask(jq)=true;
    end
end
end

%% LER safe label_pair elimination rule Theorem4
function [Lidx,Ridx] = ler_rule(X,Y,W,B,tau,gamma)
Lidx = []; Ridx=[];
[n,~]=size(X);
for i=1:n
    xi = X(i,:); yi=Y(i,:);
    Y_i = find(yi==1); Ybar_i = find(yi==0);
    for p = Y_i
        for q = Ybar_i
            t_ipq =1 - ((W(:,p)-W(:,q))'*xi' + B(p)-B(q));
            lb_val = t_ipq;
            ub_val = t_ipq;
            if lb_val > 1
                Lidx = [Lidx; i,p,q];
            elseif ub_val < (1-gamma)
                Ridx = [Ridx;i,p,q];
            end
        end
    end
end
end
