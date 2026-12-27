use anyhow::Result;
use raffine::tree::Tree;
use raffine::tree::ValID;
use symbolica::domains::integer::IntegerRing;
use symbolica::domains::rational_polynomial::RationalPolynomial;
pub type Poly = RationalPolynomial<IntegerRing, u32>;

pub(crate) fn get_max_param_ivar<'a>(tree: &Tree<'a>) -> Result<(isize, isize)> {
    let mut max_param = -1;
    let mut max_ivar = -1;
    match tree {
        Tree::For {
            lower_bound_operands,
            upper_bound_operands,
            ivar,
            body,
            ..
        } => {
            let ValID::IVar(n) = ivar else {
                return Err(anyhow::anyhow!("invalid tree"));
            };
            max_ivar = max_ivar.max(*n as isize);
            for id in lower_bound_operands
                .iter()
                .chain(upper_bound_operands.iter())
            {
                match id {
                    ValID::Symbol(n) => {
                        max_param = max_param.max(*n as isize);
                    }
                    ValID::IVar(n) => {
                        max_ivar = max_ivar.max(*n as isize);
                    }
                    _ => {}
                }
            }
            let (param, ivar) = get_max_param_ivar(body)?;
            max_param = max_param.max(param);
            max_ivar = max_ivar.max(ivar);
        }
        Tree::Block(blk) => {
            for subtree in blk.iter() {
                let (param, ivar) = get_max_param_ivar(subtree)?;
                max_param = max_param.max(param);
                max_ivar = max_ivar.max(ivar);
            }
        }
        Tree::Access { operands, .. } => {
            for id in operands.iter() {
                match id {
                    ValID::Symbol(n) => {
                        max_param = max_param.max(*n as isize);
                    }
                    ValID::IVar(n) => {
                        max_ivar = max_ivar.max(*n as isize);
                    }
                    _ => {}
                }
            }
        }
        Tree::If { r#then, r#else, .. } => {
            let (then_param, then_ivar) = get_max_param_ivar(then)?;
            let (else_param, else_ivar) = r#else
                .map(|r| get_max_param_ivar(r))
                .unwrap_or(Ok((-1, -1)))?;
            max_param = max_param.max(then_param).max(else_param);
            max_ivar = max_ivar.max(then_ivar).max(else_ivar);
        }
    }
    Ok((max_param, max_ivar))
}

pub(crate) fn get_max_array_dim<'a>(tree: &Tree<'a>) -> Result<usize> {
    match tree {
        Tree::For { body, .. } => get_max_array_dim(body),
        Tree::Block(blk) => blk.iter().try_fold(0, |acc, subtree| {
            let dim = get_max_array_dim(subtree)?;
            Ok(dim.max(acc))
        }),
        Tree::Access { map, .. } => Ok(map.num_results()),
        Tree::If { then, r#else, .. } => {
            let a = get_max_array_dim(then)?;
            let b = r#else.map(|r| get_max_array_dim(r)).unwrap_or(Ok(0))?;
            Ok(a.max(b))
        }
    }
}
