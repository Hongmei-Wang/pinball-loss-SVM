function [HammingLoss,RankingLoss,OneError,Coverage,AveragePrecision] = predict_pin_enr(Xte,Yte,W,B)
% multi_label evaluation metrics for pin_ENR
[n,Q] = size(Yte);
f_mat = Xte*W + repmat(B,n,1);

HammingLoss =0;
RankingLoss =0;
OneError =0;
Coverage =0;
AveragePrecision =0;

for i=1:n
    yi = Yte(i,:);
    fi = f_mat(i,:);
    Y_i = find(yi==1);
    Ybar_i = find(yi==0);
    %% Hamming loss
    pred_label = double(fi>0);
    HammingLoss = HammingLoss + nnz(xor(pred_label,yi))/Q;

    %% Ranking loss
    cnt_viol =0;
    for p = Y_i
        for q = Ybar_i
            if(fi(p) <= fi(q)), cnt_viol = cnt_viol+1; end
        end
    end
    if(~isempty(Y_i) && ~isempty(Ybar_i))
        RankingLoss = RankingLoss + cnt_viol/(length(Y_i)*length(Ybar_i));
    end

    %% One_error
    [~,pos] = max(fi);
    if(yi(pos)~=1), OneError = OneError+1; end

    %% Coverage
    [~,rankidx] = sort(fi,'descend');
    rk = find(ismember(rankidx,Y_i));
    Coverage = Coverage + max(rk);

    %% Average precision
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
