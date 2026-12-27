//! Short names for other phones: "phone 1", "phone 2", in the order this page
//! first heard of them. Kept while the page is open, also across sessions, so
//! one name never means two phones in the list.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhoneNumbers {
    peer_ids_in_order: Vec<u32>,
}

impl PhoneNumbers {
    pub fn number_of(&mut self, peer_id: u32) -> usize {
        let position = self.peer_ids_in_order.iter().position(|known| *known == peer_id).unwrap_or_else(|| {
            self.peer_ids_in_order.push(peer_id);
            self.peer_ids_in_order.len() - 1
        });
        position + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phone_keeps_its_number() {
        let mut numbers = PhoneNumbers::default();
        assert_eq!(numbers.number_of(2_156_137_779), 1);
        assert_eq!(numbers.number_of(9), 2);
        assert_eq!(numbers.number_of(2_156_137_779), 1);
    }
}
