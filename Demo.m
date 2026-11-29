clear; clc; close all; rng(0);

n = 300; m = 2; Q = 3;
X = zeros(n,m);
Y = zeros(n,Q);
mu1 = [0,0]; Sigma1 = [1 0;0 1];
mu2 = [4,12]; Sigma2 = [1 0;0 1];
mu3 = [8,6]; Sigma3 = [1 0;0 2];

for i = 1:100
    X(i,:) = mvnrnd(mu1,Sigma1);
    Y(i,:) = [1,0,0];
end
for i = 101:200
    X(i,:) = mvnrnd(mu2,Sigma2);
    Y(i,:) = [0,1,0];
end
for i = 201:300
    X(i,:) = mvnrnd(mu3,Sigma3);
    Y(i,:) = [0,0,1];
end


X = zscore(X);


c = cvpartition(n,'HoldOut',0.2);
Xtr = X(c.training,:); Ytr = Y(c.training,:);
Xte = X(c.test,:);    Yte = Y(c.test,:);


C      = 1.0;
lambda = 1e-3;
tau    = 0.3;
gamma  = 0.05;  % smooth param paper
tol    = 0.001;
max_iter = 800;


fprintf('==== Running pin_ENR (SDCA) ====\n');
[W,B,obj_hist,err_hist] = pin_enr_sdca(Xtr,Ytr,C,lambda,tau,gamma,tol,max_iter);
% predict
[hl,rl,oe,covg,avepre] = predict_pin_enr(Xte,Yte,W,B);
fprintf('pin_ENR Results:\n');
fprintf('HammingLoss=%.4f, RankingLoss=%.4f\n',hl,rl);
fprintf('OneError=%.4f, Coverage=%.4f, AvgPrec=%.4f\n',oe,covg,avepre);




fprintf('\n==== Running FLER_pin_ENR ====\n');
[Wf,Bf,obj_hist_f,err_hist_f] = fler_pin_enr(Xtr,Ytr,C,lambda,tau,gamma,tol,max_iter);
[hl_f,rl_f,oe_f,covg_f,avepre_f] = predict_pin_enr(Xte,Yte,Wf,Bf);
fprintf('FLER_pin_ENR Results:\n');
fprintf('HammingLoss=%.4f, RankingLoss=%.4f\n',hl_f,rl_f);
fprintf('OneError=%.4f, Coverage=%.4f, AvgPrec=%.4f\n',oe_f,covg_f,avepre_f);

function [W,B,obj_history,err_history] = pin_enr_sdca(X,Y,C,lambda,tau,gamma,tol,max_iter)
[n,m] = size(X);
Q = size(Y,2);
W = zeros(m,Q);
B = zeros(1,Q);
obj_history = []; err_history = [];

for k_iter = 1:max_iter
    idx_rand = randperm(n);
    for s = 1:n
        i = idx_rand(s);
        xi = X(i,:);
        yi = Y(i,:);
        Y_i = find(yi ==1);
        Ybar_i = find(yi ==0);
        vi = length(Y_i)*length(Ybar_i);
        if vi ==0, continue; end
        for p = Y_i
            for q = Ybar_i
                t_ipq = 1 - ((W(:,p)-W(:,q))'*xi' + (B(p)-B(q)));
                d_ell = smooth_pinball_deriv(t_ipq,tau,gamma);
                eta_step = 1.0/(C+1/gamma);
                delta_theta = eta_step * (-d_ell);
                W(:,p) = W(:,p) + delta_theta * xi';
                W(:,q) = W(:,q) - delta_theta * xi';
                B(p) = B(p)+delta_theta;
                B(q) = B(q)-delta_theta;
            end
        end
    end
    %% proximal elastic_net
    for k =1:Q
        for j =1:m
            wj = W(j,k);
            wj = sign(wj)*max(abs(wj)-lambda/C,0)/(1+1/C);
            W(j,k)=wj;
        end
    end
    fval = compute_pin_enr_obj(X,Y,W,B,C,lambda,tau,gamma);
    obj_history(end+1)=fval;
    if(k_iter>1)
        rel_err = abs(obj_history(end)-obj_history(end-1))/(1+abs(obj_history(end-1)));
    else
        rel_err =1.0;
    end
    err_history(end+1)=rel_err;
    if(mod(k_iter,5)==0)
        fprintf('iter=%d obj=%.6f rel_err=%.4e\n',k_iter,fval,rel_err);
    end
    if(rel_err < tol)
        fprintf('pin_ENR converged iter=%d rel_err=%.4e < tol=%.3f\n',k_iter,rel_err,tol);
        break;
    end
end
end

function [W,B,obj_history,err_history] = fler_pin_enr(X,Y,C,lambda,tau,gamma,tol,max_iter)
[n,m]=size(X); Q=size(Y,2);
W = zeros(m,Q);
B = zeros(1,Q);
obj_history=[]; err_history=[];
F_tilde = false(m*Q,1);

for k_iter = 1:max_iter
    [F_tilde_new] = fer_rule(X,Y,W,B,C,lambda);
    F_tilde = F_tilde | F_tilde_new;
    [L_new,R_new] = ler_rule(X,Y,W,B,tau,gamma);
    W(F_tilde(:)) = 0;

    [W_sub,B_sub,~,~] = pin_enr_sdca(X,Y,C,lambda,tau,gamma,tol,round(max_iter/4));
    W = W_sub; B = B_sub;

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

function dval = smooth_pinball_deriv(z,tau,gamma)
if(z < 0)
    dval = -tau;
elseif(z >=0 && z <= gamma)
    dval = (2*z + tau*(2*z -2*gamma))/(2*gamma);
else
    dval = 1;
end
end

function val = smooth_pinball(z,tau,gamma)
if(z <0)
    val = -tau*(z - gamma/2);
elseif(z>=0 && z <=gamma)
    val = (z^2 + tau*(z-gamma)^2)/(2*gamma);
else
    val = z - gamma/2;
end
end

function fval = compute_pin_enr_obj(X,Y,W,B,C,lambda,tau,gamma)
[n,~]=size(X); Q=size(Y,2);
loss_sum =0;
for i=1:n
    xi = X(i,:); yi=Y(i,:);
    Y_i = find(yi==1); Ybar_i = find(yi==0);
    vi = length(Y_i)*length(Ybar_i);
    if vi ==0, continue; end
    for p = Y_i
        for q = Ybar_i
            t_ipq = 1 - ((W(:,p)-W(:,q))'*xi' + B(p)-B(q));
            loss_sum = loss_sum + smooth_pinball(t_ipq,tau,gamma)/vi;
        end
    end
end
loss_avg = loss_sum / n;
reg_l2 = 0.5*C * sum(vecnorm(W,2,1).^2);
reg_l1 = lambda * sum(sum(abs(W)));
fval = loss_avg + reg_l2 + reg_l1;
end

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

function [Lidx,Ridx] = ler_rule(X,Y,W,B,tau,gamma)
Lidx = []; Ridx=[];
[n,~]=size(X);
for i=1:n
    xi = X(i,:); yi=Y(i,:);
    Y_i = find(yi==1); Ybar_i = find(yi==0);
    for p = Y_i
        for q = Ybar_i
            t_ipq =1 - ((W(:,p)-W(:,q))'*xi' + B(p)-B(q));
            if t_ipq > 1
                Lidx = [Lidx; i,p,q];
            elseif t_ipq < (1-gamma)
                Ridx = [Ridx;i,p,q];
            end
        end
    end
end
end

function [HammingLoss,RankingLoss,OneError,Coverage,AveragePrecision] = predict_pin_enr(Xte,Yte,W,B)
[n,Q] = size(Yte);
f_mat = Xte*W + repmat(B,n,1);
HammingLoss =0; RankingLoss =0; OneError =0; Coverage =0; AveragePrecision =0;

for i=1:n
    yi = Yte(i,:);
    fi = f_mat(i,:);
    Y_i = find(yi==1);
    Ybar_i = find(yi==0);
    pred_label = double(fi>0);
    HammingLoss = HammingLoss + nnz(xor(pred_label,yi))/Q;

    cnt_viol =0;
    for p = Y_i
        for q = Ybar_i
            if(fi(p) <= fi(q)), cnt_viol = cnt_viol+1; end
        end
    end
    if(~isempty(Y_i) && ~isempty(Ybar_i))
        RankingLoss = RankingLoss + cnt_viol/(length(Y_i)*length(Ybar_i));
    end

    [~,pos] = max(fi);
    if(yi(pos)~=1), OneError = OneError+1; end

    [~,rankidx] = sort(fi,'descend');
    rk = find(ismember(rankidx,Y_i));
    Coverage = Coverage + max(rk);

    poslist = find(yi==1);
    sum_ap =0;
    for t = poslist
        rt = find(rankidx == t);
        cnt_hit = sum(ismember(rankidx(1:rt),poslist));
        sum_ap = sum_ap + cnt_hit / rt;
    end
    if(~isempty(poslist))
        AveragePrecision = AveragePrecision + sum_ap/length(poslist);
    end
end
HammingLoss = HammingLoss / n;
RankingLoss = RankingLoss /n;
OneError = OneError /n;
Coverage = (Coverage /n ) -1;
AveragePrecision = AveragePrecision /n;
end
