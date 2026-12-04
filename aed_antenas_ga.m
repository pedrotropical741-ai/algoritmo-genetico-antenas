function aed_antenas_ga
clear; clc; close all;
P = parametros();
tab = zeros(P.runs, 5);
res = cell(P.runs, 1);
for r = 1:P.runs
    rng(r);
    res{r} = executarGA(P);
    [cob, area] = cobertura(res{r}.best, P);
    n = sum(res{r}.best(:,3) > 0.5);
    tab(r,:) = [r, n, area, 100*cob, res{r}.bestFit];
end
fprintf('\nExec  Antenas  Area(km2)  Cobertura(%%)  Fitness\n');
fprintf('%4d  %7d  %9.2f  %12.2f  %7.4f\n', tab');
fprintf('\nMedia   : area %.2f | cob %.2f%% | fitness %.4f\n', mean(tab(:,3)), mean(tab(:,4)), mean(tab(:,5)));
fprintf('Desvio  : area %.2f | cob %.2f%% | fitness %.4f\n', std(tab(:,3)), std(tab(:,4)), std(tab(:,5)));
fprintf('Melhor  : area %.2f | cob %.2f%% | fitness %.4f\n', max(tab(:,3)), max(tab(:,4)), max(tab(:,5)));
[~, ib] = max(tab(:,5));
melhor = res{ib};
fprintf('\nMelhor solucao (execucao %d):\n', ib);
at = melhor.best(melhor.best(:,3) > 0.5, :);
for k = 1:size(at,1)
    fprintf('Antena %d: x = %.3f km, y = %.3f km\n', k, at(k,1), at(k,2));
end
[cob, area] = cobertura(melhor.best, P);
fprintf('Quantidade: %d | Area coberta: %.2f km2 | Cobertura: %.2f%% | Fitness: %.4f\n', size(at,1), area, 100*cob, melhor.bestFit);
graficos(melhor, P, ib);
if P.estudo
    estudoParametros(P);
end
end

function P = parametros()
P.L = sqrt(200);
P.R = 10;
P.nMax = 5;
P.pop = 80;
P.gen = 150;
P.pc = 0.85;
P.pm = 0.15;
P.sigma = 1.0;
P.elite = 2;
P.tour = 3;
P.wCob = 0.85;
P.wAnt = 0.15;
P.res = 0.1;
P.runs = 10;
P.estudo = false;
v = P.res/2 : P.res : P.L - P.res/2;
[P.gx, P.gy] = meshgrid(v, v);
end

function ind = novoIndividuo(P)
ind = zeros(P.nMax, 3);
ind(:,1) = P.L * rand(P.nMax, 1);
ind(:,2) = P.L * rand(P.nMax, 1);
ind(:,3) = double(rand(P.nMax, 1) > 0.5);
ind = garantirUma(ind);
end

function ind = garantirUma(ind)
if ~any(ind(:,3) > 0.5)
    ind(randi(size(ind,1)), 3) = 1;
end
end

function [cob, area] = cobertura(ind, P)
mask = false(size(P.gx));
for k = find(ind(:,3) > 0.5)'
    mask = mask | ((P.gx - ind(k,1)).^2 + (P.gy - ind(k,2)).^2 <= P.R^2);
end
cob = sum(mask(:)) / numel(mask);
area = cob * P.L^2;
end

function f = fitness(ind, P)
n = sum(ind(:,3) > 0.5);
cob = cobertura(ind, P);
f = P.wCob * cob + P.wAnt * (1 - (n - 1) / (P.nMax - 1));
end

function i = torneio(fit, k)
c = randi(numel(fit), k, 1);
[~, j] = max(fit(c));
i = c(j);
end

function [c1, c2] = cruzar(a, b, P)
alfa = rand(P.nMax, 1);
c1 = a;
c2 = b;
c1(:,1:2) = alfa .* a(:,1:2) + (1 - alfa) .* b(:,1:2);
c2(:,1:2) = alfa .* b(:,1:2) + (1 - alfa) .* a(:,1:2);
troca = rand(P.nMax, 1) > 0.5;
c1(troca,3) = b(troca,3);
c2(troca,3) = a(troca,3);
c1 = garantirUma(c1);
c2 = garantirUma(c2);
end

function ind = mutar(ind, P)
for k = 1:P.nMax
    if rand < P.pm
        ind(k,1:2) = ind(k,1:2) + P.sigma * randn(1, 2);
    end
    if rand < P.pm / 2
        ind(k,3) = 1 - ind(k,3);
    end
end
ind(:,1:2) = min(max(ind(:,1:2), 0), P.L);
ind = garantirUma(ind);
end

function R = executarGA(P)
N = P.pop;
pop = zeros(P.nMax, 3, N);
for i = 1:N
    pop(:,:,i) = novoIndividuo(P);
end
fit = zeros(N, 1);
R.hBest = zeros(P.gen, 1);
R.hMean = zeros(P.gen, 1);
R.hArea = zeros(P.gen, 1);
for g = 1:P.gen
    for i = 1:N
        fit(i) = fitness(pop(:,:,i), P);
    end
    [fit, idx] = sort(fit, 'descend');
    pop = pop(:,:,idx);
    [~, ar] = cobertura(pop(:,:,1), P);
    R.hBest(g) = fit(1);
    R.hMean(g) = mean(fit);
    R.hArea(g) = ar;
    nova = zeros(size(pop));
    nova(:,:,1:P.elite) = pop(:,:,1:P.elite);
    k = P.elite + 1;
    while k <= N
        a = pop(:,:,torneio(fit, P.tour));
        b = pop(:,:,torneio(fit, P.tour));
        if rand < P.pc
            [c1, c2] = cruzar(a, b, P);
        else
            c1 = a;
            c2 = b;
        end
        nova(:,:,k) = mutar(c1, P);
        k = k + 1;
        if k <= N
            nova(:,:,k) = mutar(c2, P);
            k = k + 1;
        end
    end
    pop = nova;
end
for i = 1:N
    fit(i) = fitness(pop(:,:,i), P);
end
[R.bestFit, ib] = max(fit);
R.best = pop(:,:,ib);
end

function graficos(R, P, ib)
figure('Name', sprintf('Melhor execucao (%d)', ib), 'Position', [100 100 1200 400]);
subplot(1,3,1);
hold on; axis equal;
rectangle('Position', [0 0 P.L P.L], 'EdgeColor', 'k', 'LineWidth', 2);
at = R.best(R.best(:,3) > 0.5, :);
for k = 1:size(at,1)
    rectangle('Position', [at(k,1)-P.R at(k,2)-P.R 2*P.R 2*P.R], 'Curvature', [1 1], 'EdgeColor', [0 0.45 0.74], 'LineWidth', 1.5);
    plot(at(k,1), at(k,2), 'r^', 'MarkerFaceColor', 'r', 'MarkerSize', 9);
end
xlim([-P.R P.L+P.R]);
ylim([-P.R P.L+P.R]);
xlabel('x (km)');
ylabel('y (km)');
title('Regiao, antenas e coberturas');
grid on;
subplot(1,3,2);
plot(1:P.gen, R.hBest, 'b', 'LineWidth', 1.8); hold on;
plot(1:P.gen, R.hMean, 'r--', 'LineWidth', 1.2);
xlabel('Geracao');
ylabel('Fitness');
legend('Melhor', 'Media', 'Location', 'southeast');
title('Evolucao do fitness');
grid on;
subplot(1,3,3);
plot(1:P.gen, R.hArea, 'g', 'LineWidth', 1.8);
xlabel('Geracao');
ylabel('Area coberta (km^2)');
title('Area coberta por geracao');
grid on;
end

function estudoParametros(P)
P.gen = 100;
valoresPm = [0.05 0.15 0.30];
valoresPop = [20 80 200];
fprintf('\nEstudo de parametros (media de %d execucoes)\n', P.runs);
fprintf('pm      pop    fitness medio   desvio\n');
for pm = valoresPm
    for pp = valoresPop
        Q = P;
        Q.pm = pm;
        Q.pop = pp;
        f = zeros(P.runs, 1);
        for r = 1:P.runs
            rng(r);
            out = executarGA(Q);
            f(r) = out.bestFit;
        end
        fprintf('%.2f  %5d   %12.4f   %.4f\n', pm, pp, mean(f), std(f));
    end
end
end
