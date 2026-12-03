"""Cinemática inversa das pernas do Spot."""
import mujoco
import numpy as np


IK_GAIN = 0.55
IK_DAMP = 0.015
IK_ITER = 12
PERNAS = ("fl", "fr", "hl", "hr")


class CinematicaInversa:

    def __init__(self, model, data):

        self.model = model
        self.work = mujoco.MjData(model)

        self.home_qpos = data.qpos.copy()
        self.home_ctrl = data.ctrl.copy()

        self.base_id = model.body("body").id

        self.pernas = {}

        for perna in PERNAS:

            nomes = [
                f"{perna}_hx",
                f"{perna}_hy",
                f"{perna}_kn"
            ]

            joints = [
                model.joint(nome).id
                for nome in nomes
            ]

            qadr = [
                int(model.jnt_qposadr[j])
                for j in joints
            ]

            dofs = [
                int(model.jnt_dofadr[j])
                for j in joints
            ]

            actuators = [
                model.actuator(nome).id
                for nome in nomes
            ]

            # Corpo inferior da perna
            body_id = model.body(
                f"{perna}_lleg"
            ).id

            # Aproximacao inicial do pe:
            # centro da geometria mais baixa
            # pertencente a parte inferior da perna.
            geoms = [
                i for i in range(model.ngeom)
                if model.geom_bodyid[i] == body_id
            ]

            if not geoms:
                raise ValueError(
                    f"Nenhuma geometria em {perna}_lleg"
                )

            geom_id = min(
                geoms,
                key=lambda i: data.geom_xpos[i, 2]
            )

            # Ponto fixo no referencial do corpo
            R_leg = data.xmat[body_id].reshape(3, 3)
            p_leg = data.xpos[body_id]

            p_world = data.geom_xpos[geom_id].copy()

            p_local = R_leg.T @ (
                p_world - p_leg
            )

            # Posicao do ponto no referencial
            # do tronco, na pose home
            R_base = data.xmat[
                self.base_id
            ].reshape(3, 3)

            p_base = data.xpos[self.base_id]

            home_pos = R_base.T @ (
                p_world - p_base
            )

            self.pernas[perna] = {
                "body": body_id,
                "geom": geom_id,
                "local": p_local,
                "home": home_pos,
                "qadr": qadr,
                "dofs": dofs,
                "actuators": actuators
            }

            print(
                perna,
                "ponto inicial:",
                np.round(home_pos, 3),
                "geom:",
                model.geom(geom_id).name
            )

    def resolver(self, perna, alvo_base, q_inicial):

        info = self.pernas[perna]

        # Estado de referencia do modelo
        self.work.qpos[:] = self.home_qpos
        self.work.qvel[:] = 0

        qadr = info["qadr"]
        dofs = info["dofs"]

        self.work.qpos[qadr] = q_inicial

        for _ in range(IK_ITER):

            mujoco.mj_forward(
                self.model, self.work
            )

            # Converte alvo do tronco para mundo
            R_base = self.work.xmat[
                self.base_id
            ].reshape(3, 3)

            p_base = self.work.xpos[
                self.base_id
            ]

            alvo_world = (
                p_base + R_base @ alvo_base
            )

            # Ponto atual da extremidade da perna
            body_id = info["body"]

            R_leg = self.work.xmat[
                body_id
            ].reshape(3, 3)

            p_atual = (
                self.work.xpos[body_id]
                + R_leg @ info["local"]
            )

            erro = alvo_world - p_atual

            if np.linalg.norm(erro) < 1e-4:
                break

            # Jacobiano do ponto no mundo
            jacp = np.zeros(
                (3, self.model.nv)
            )

            jacr = np.zeros(
                (3, self.model.nv)
            )

            mujoco.mj_jac(
                self.model,
                self.work,
                jacp,
                jacr,
                p_atual,
                body_id
            )

            # Apenas as 3 articulacoes da perna
            J = jacp[:, dofs]

            A = (
                J @ J.T
                + IK_DAMP**2 * np.eye(3)
            )

            dq = (
                IK_GAIN
                * J.T
                @ np.linalg.solve(A, erro)
            )

            # Limita atualizacoes bruscas
            dq = np.clip(dq, -0.08, 0.08)

            self.work.qpos[qadr] += dq

            for k, j in enumerate(
                [
                    self.model.joint(
                        f"{perna}_{eixo}"
                    ).id
                    for eixo in ("hx", "hy", "kn")
                ]
            ):
                if self.model.jnt_limited[j]:
                    self.work.qpos[qadr[k]] = np.clip(
                        self.work.qpos[qadr[k]],
                        self.model.jnt_range[j, 0],
                        self.model.jnt_range[j, 1]
                    )

        return self.work.qpos[qadr].copy()


# ==============================================
# GERADOR DE TRAJETORIAS
# ==============================================
