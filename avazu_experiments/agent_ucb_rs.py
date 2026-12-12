import numpy as np


class UCB_RSAgent:
    def __init__(
        self,
        ref_profiles,
        num_products=50,
        mode='I',
        alpha=0.05,
        lmbda=0.5,
        N=15,
        theta=0.5,
        T_horizon=100,
    ):
        self.ref_profiles = ref_profiles
        self.num_products = num_products
        self.mode = mode  # 'I', 'II', or 'III'
        self.alpha = alpha
        self.lmbda = lmbda
        self.N = N
        self.theta = theta
        self.T_horizon = T_horizon

        # Pre-stack reference matrices for fast vectorized cosine similarity
        if len(ref_profiles) > 0:
            self.ref_chi_mat = np.array([p['chi'] for p in ref_profiles], dtype=np.float64)
            self.ref_nu_mat = np.array([p['nu'] for p in ref_profiles], dtype=np.float64)
            self.ref_chi_norms = np.linalg.norm(self.ref_chi_mat, axis=1)
            self.ref_nu_norms = np.linalg.norm(self.ref_nu_mat, axis=1)
            self.global_chi_prior = np.mean(self.ref_chi_mat, axis=0)
            self.global_nu_prior = np.mean(self.ref_nu_mat, axis=0)
        else:
            self.ref_chi_mat = np.zeros((1, num_products))
            self.ref_nu_mat = np.zeros((1, num_products))
            self.ref_chi_norms = np.ones(1)
            self.ref_nu_norms = np.ones(1)
            self.global_chi_prior = np.zeros(num_products)
            self.global_nu_prior = np.zeros(num_products)

        self.reset()

    def reset(self):
        """Resets global and per-user state."""
        self.global_counts = np.zeros(self.num_products, dtype=np.float64)
        self.global_clicks = np.zeros(self.num_products, dtype=np.float64)
        self.start_new_user()

    def start_new_user(self):
        """Resets current user's session features while keeping reference set R."""
        self.counts = np.zeros(self.num_products, dtype=np.float64)
        self.attempt_counts = np.zeros(self.num_products, dtype=np.float64)
        self.values = np.zeros(self.num_products, dtype=np.float64)
        self.t = 0

        self.current_user_nu = np.zeros(self.num_products, dtype=np.float64)
        self.current_user_chi = np.zeros(self.num_products, dtype=np.float64)
        self.current_user_chi_counts = np.zeros(self.num_products, dtype=np.float64)

        self.chi_hat = self.global_chi_prior.copy()
        self.nu_hat = self.global_nu_prior.copy()
        self.ref_calculated = False

    def observe_organic(self, arm):
        self.current_user_nu[arm] += 1.0
        self.ref_calculated = False

    def _cosine_sim_Batch(self, vec, mat, mat_norms):
        v_norm = np.linalg.norm(vec)
        if v_norm == 0:
            return np.zeros(len(mat))
        denom = v_norm * mat_norms
        valid = denom > 0
        sims = np.zeros(len(mat), dtype=np.float64)
        sims[valid] = np.dot(mat[valid], vec) / denom[valid]
        return sims

    def _compute_referrals(self):
        if len(self.ref_profiles) == 0:
            return

        total_org = np.sum(self.current_user_nu)
        norm_nu = self.current_user_nu / max(1.0, total_org)

        # Combine current user's instant CTR with global empirical CTR when user starts cold
        global_ctr = np.divide(
            self.global_clicks,
            self.global_counts,
            out=np.zeros_like(self.global_clicks),
            where=self.global_counts > 0,
        )
        chi_vec = np.where(self.current_user_chi_counts > 0, self.current_user_chi, global_ctr)

        if self.mode == 'I':
            sims = self._cosine_sim_Batch(chi_vec, self.ref_chi_mat, self.ref_chi_norms)
        elif self.mode == 'II':
            sims = self._cosine_sim_Batch(norm_nu, self.ref_nu_mat, self.ref_nu_norms)
        else:  # mode == 'III': combined feature vector (chi + theta * nu)
            user_comb = chi_vec + self.theta * norm_nu
            ref_comb = self.ref_chi_mat + self.theta * self.ref_nu_mat
            ref_comb_norms = np.linalg.norm(ref_comb, axis=1)
            sims = self._cosine_sim_Batch(user_comb, ref_comb, ref_comb_norms)

        # Algorithm 2: Select top-N most similar referred users (Eq. 5)
        top_idx = np.argsort(sims)[::-1][: self.N]
        top_sims = sims[top_idx]
        sim_sum = np.sum(top_sims)

        if sim_sum > 1e-9:
            # Equation 6: Similarity-weighted output features
            self.chi_hat = np.dot(top_sims, self.ref_chi_mat[top_idx]) / sim_sum
            self.nu_hat = np.dot(top_sims, self.ref_nu_mat[top_idx]) / sim_sum
        else:
            self.chi_hat = self.global_chi_prior.copy()
            self.nu_hat = self.global_nu_prior.copy()

        self.ref_calculated = True

    def act(self):
        self.t += 1

        if not self.ref_calculated:
            self._compute_referrals()

        total_org = np.sum(self.current_user_nu)
        norm_nu = self.current_user_nu / max(1.0, total_org)

        # Instant average reward mu_{i,t}: blend user clicks with global empirical mean
        global_ctr = np.divide(
            self.global_clicks,
            self.global_counts,
            out=self.global_chi_prior.copy(),
            where=self.global_counts > 0,
        )
        chi_instant = np.where(self.counts > 0, self.values, global_ctr)

        # Section V (Page 5): Compute estimated mean reward mu_tilde for Modes I, II, III
        if self.mode == 'I':
            mu_tilde = self.lmbda * chi_instant + (1.0 - self.lmbda) * self.chi_hat
        elif self.mode == 'II':
            mu_tilde = self.lmbda * (chi_instant + 0.5 * norm_nu) + (1.0 - self.lmbda) * self.chi_hat
        else:  # Mode 'III' (Equation on Page 5, right column)
            mu_tilde = self.lmbda * (chi_instant + self.theta * norm_nu) + (1.0 - self.lmbda) * (
                self.chi_hat + self.theta * self.nu_hat
            )

        # Equations 7 & 8: Warm-start confidence bound xi_{i,t}
        effective_n = self.counts + 0.25 * self.attempt_counts
        xi = np.where(
            effective_n == 0,
            np.sqrt((self.alpha * np.log(self.T_horizon)) / float(self.T_horizon)),
            np.sqrt((self.alpha * np.log(max(2, self.t))) / effective_n),
        )

        ucb_rs_score = mu_tilde + xi
        chosen_arm = int(np.argmax(ucb_rs_score))
        self.attempt_counts[chosen_arm] += 1.0
        return chosen_arm

    def update(self, arm, reward):
        self.counts[arm] += 1.0
        n = self.counts[arm]
        self.values[arm] = ((n - 1.0) / n) * self.values[arm] + (1.0 / n) * float(reward)

        self.global_counts[arm] += 1.0
        self.global_clicks[arm] += float(reward)

        self.current_user_chi_counts[arm] += 1.0
        cn = self.current_user_chi_counts[arm]
        self.current_user_chi[arm] = (
            ((cn - 1.0) / cn) * self.current_user_chi[arm] + (1.0 / cn) * float(reward)
        )

        self._compute_referrals()