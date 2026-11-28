"""Analytic checks of the three self-distillation equations."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from losses import esd_loss, lsd_loss, psd_loss


def time_like(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, *([1] * (x.ndim - 1)))


class AffineFlow(nn.Module):
    """Analytic v(x,s,t)=a*x+b*s+c*t+d; x is [B, *event_shape]."""

    def __init__(self) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.tensor([0.2, -0.3, 0.4, 0.7], dtype=torch.float64))

    def evaluate_velocity(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a, b, c, d = self.coefficients
        return a * x + b * time_like(s, x) + c * time_like(t, x) + d

    def forward(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x + time_like(t - s, x) * self.evaluate_velocity(x, s, t)


def schedules(noisy: bool = False) -> dict:
    return dict(alpha=lambda t: 1-t, alpha_dot=lambda t: -torch.ones_like(t),
                beta=lambda t: t, beta_dot=torch.ones_like,
                gamma=(lambda t: t*(1-t)) if noisy else torch.zeros_like,
                gamma_dot=(lambda t: 1-2*t) if noisy else torch.zeros_like)


def norm_squared(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).square().mean()


class SelfDistillationTests(unittest.TestCase):
    def test_equations_against_closed_form_for_vectors_and_spectrograms(self) -> None:
        for shape in [(2, 3), (2, 2, 3, 4)]:
            for noisy in (False, True):
                with self.subTest(shape=shape, noisy=noisy):
                    model = AffineFlow()
                    x0, x1, z = [torch.randn(shape, dtype=torch.float64) for _ in range(3)]
                    s = torch.tensor([.1, .3], dtype=torch.float64)
                    t = torch.tensor([.8, .7], dtype=torch.float64)
                    u = (s+t)/2
                    Is = (1-time_like(s,x0))*x0 + time_like(s,x0)*x1
                    It = (1-time_like(t,x0))*x0 + time_like(t,x0)*x1
                    target = x1-x0
                    if noisy:
                        Is = Is + time_like(s*(1-s),x0)*z
                        It = It + time_like(t*(1-t),x0)*z
                        target = target + time_like(1-2*t,x0)*z
                    a,b,c,_ = model.coefficients
                    h = time_like(t-s,x0)
                    v = model.evaluate_velocity(Is,s,t)
                    X = model(Is,s,t)
                    diagonal = norm_squared((model.evaluate_velocity(It,t,t)-target)[:1])
                    expected_lsd = norm_squared((v+h*c-model.evaluate_velocity(X,t,t))[1:])+diagonal
                    expected_esd = norm_squared((-v+h*b+(1+h*a)*model.evaluate_velocity(Is,s,s))[1:])+diagonal
                    expected_psd = norm_squared((X-model(model(Is,s,u),u,t))[1:])+diagonal
                    for loss_fn, expected in [(lsd_loss,expected_lsd),(esd_loss,expected_esd),(psd_loss,expected_psd)]:
                        with patch('losses.torch.randn_like', return_value=z):
                            actual = loss_fn(model,x0,x1,s,t,**schedules(noisy),**({'u':u} if loss_fn is psd_loss else {}))
                        torch.testing.assert_close(actual,expected)

    def test_parameter_gradients_match_closed_form_for_every_stopgrad_mode(self) -> None:
        x0=torch.randn(2,3,dtype=torch.float64); x1=torch.randn_like(x0)
        s=torch.tensor([.1,.3],dtype=torch.float64); t=torch.tensor([.8,.7],dtype=torch.float64)
        u=(s+t)/2; Is=(1-s[:,None])*x0+s[:,None]*x1; It=(1-t[:,None])*x0+t[:,None]*x1
        for fn in (lsd_loss,esd_loss,psd_loss):
            for mode in (["none","convex","full"] if fn is esd_loss else ["none","convex"]):
                with self.subTest(loss=fn.__name__,mode=mode):
                    model=AffineFlow()
                    a,b,c,_=model.coefficients; h=(t-s)[:,None]
                    v=model.evaluate_velocity(Is,s,t)
                    diagonal=norm_squared((model.evaluate_velocity(It,t,t)-(x1-x0))[:1])
                    if fn is lsd_loss:
                        target=model.evaluate_velocity(model(Is,s,t),t,t)
                        if mode=="convex": target=target.detach()
                        residual=v+h*c-target
                    elif fn is esd_loss:
                        bs=model.evaluate_velocity(Is,s,s)
                        if mode!="none": bs=bs.detach()
                        advective=(1+h*a)*bs
                        if mode=="full": advective=advective.detach()
                        residual=-v+h*b+advective
                    else:
                        target=model(model(Is,s,u),u,t)
                        if mode=="convex": target=target.detach()
                        residual=model(Is,s,t)-target
                    expected=norm_squared(residual[1:])+diagonal
                    expected_grad=torch.autograd.grad(expected,model.coefficients)[0]
                    actual=fn(model,x0,x1,s,t,**schedules(),stopgrad_type=mode,
                              **({"u":u} if fn is psd_loss else {}))
                    actual_grad=torch.autograd.grad(actual,model.coefficients)[0]
                    torch.testing.assert_close(actual_grad,expected_grad)

    def test_exact_translation_has_zero_loss_and_identity_does_not(self) -> None:
        model = AffineFlow()
        with torch.no_grad():
            model.coefficients.copy_(torch.tensor([0.,0.,0.,.7]))
        x0=torch.randn(2,3,dtype=torch.float64); x1=x0+.7
        s=torch.tensor([.1,.2],dtype=torch.float64); t=torch.tensor([.7,.9],dtype=torch.float64)
        for fn in (lsd_loss,esd_loss,psd_loss):
            torch.testing.assert_close(fn(model,x0,x1,s,t,**schedules()),torch.tensor(0.,dtype=torch.float64),atol=1e-12,rtol=0)
        with torch.no_grad():
            model.coefficients.zero_()
        for fn in (lsd_loss,esd_loss,psd_loss):
            torch.testing.assert_close(fn(model,x0,x1,s,t,**schedules()),norm_squared((x1-x0)[:1]))

    def test_psd_endpoints_and_random_intermediate_time(self) -> None:
        model=AffineFlow(); x0=torch.randn(2,3,dtype=torch.float64); x1=torch.randn_like(x0)
        s=torch.tensor([.1,.2],dtype=torch.float64); t=torch.tensor([.7,.9],dtype=torch.float64)
        It=(1-t[:,None])*x0+t[:,None]*x1
        diagonal=norm_squared((model.evaluate_velocity(It,t,t)-(x1-x0))[:1])
        for u in (s,t):
            torch.testing.assert_close(psd_loss(model,x0,x1,s,t,**schedules(),u=u),diagonal)
        self.assertTrue(torch.isfinite(psd_loss(model,x0,x1,s,t,**schedules())))

    def test_batch_splits_match_analytic_components_and_psd_u_alignment(self) -> None:
        model=AffineFlow()
        x0=torch.randn(5,3,dtype=torch.float64); x1=torch.randn_like(x0)
        s=torch.linspace(.05,.25,5,dtype=torch.float64)
        t=torch.linspace(.6,.95,5,dtype=torch.float64)
        u=s+torch.linspace(.1,.9,5,dtype=torch.float64)*(t-s)
        Is=(1-s[:,None])*x0+s[:,None]*x1; It=(1-t[:,None])*x0+t[:,None]*x1
        a,b,c,_=model.coefficients; h=(t-s)[:,None]
        v=model.evaluate_velocity(Is,s,t); X=model(Is,s,t)
        residuals={lsd_loss:v+h*c-model.evaluate_velocity(X,t,t),
                   esd_loss:-v+h*b+(1+h*a)*model.evaluate_velocity(Is,s,s),
                   psd_loss:X-model(model(Is,s,u),u,t)}
        diag_residual=model.evaluate_velocity(It,t,t)-(x1-x0)
        for fraction in (0.,.2,.75,1.):
            n=int(fraction*len(s))
            for fn,residual in residuals.items():
                with self.subTest(loss=fn.__name__,fraction=fraction):
                    expected=(norm_squared(diag_residual[:n]) if n else 0)
                    expected=expected+(norm_squared(residual[n:]) if n<len(s) else 0)
                    actual=fn(model,x0,x1,s,t,**schedules(),diag_fraction=fraction,
                              **({"u":u} if fn is psd_loss else {}))
                    torch.testing.assert_close(actual,expected)
                    gradient=torch.autograd.grad(actual,model.coefficients)[0]
                    self.assertTrue(torch.isfinite(gradient).all())

    def test_single_example_and_invalid_fractions(self) -> None:
        model=AffineFlow(); x0=torch.randn(1,3,dtype=torch.float64); x1=torch.randn_like(x0)
        s=torch.tensor([.1],dtype=torch.float64); t=torch.tensor([.7],dtype=torch.float64)
        for fn in (lsd_loss,esd_loss,psd_loss):
            loss=fn(model,x0,x1,s,t,**schedules())
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss,model.coefficients)[0]).all())
            for fraction in (-.1,1.1,float("nan")):
                with self.assertRaises(ValueError):
                    fn(model,x0,x1,s,t,**schedules(),diag_fraction=fraction)


if __name__=='__main__':
    unittest.main()
