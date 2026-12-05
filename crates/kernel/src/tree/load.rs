//! A tree built aside: rows given in order, written bottom-up at full fill into extents of their own, outside any
//! write, and planted by one (`docs/design.md`, Staged values: the same three moves stage a subtree).
//!
//! The rows go into leaves as they come, each leaf written once it holds as many as fit, and the branches over the
//! leaves once the last row is in. So what is held in memory is a leaf's rows and what each leaf is to its parent. Its
//! pages go one after another into the extents it is given, a key or a value too long for a cell with them: whatever
//! is written next is counted first, and if what is left of the extent being filled is short of it, the load asks for
//! more ([`Error::NoRoom`]) and is as it was, to be given another extent and asked again. Of each extent it was given,
//! what it filled is its own, from the extent's first page on, and the rest is no part of it.
//!
//! Every page is stamped with one number given when the load begins, which is before the commit that plants it: so
//! no commit takes a page of it for its own, and a commit that plants it says it made the tree and swapped its root
//! (`Db::plant`).

use alloc::vec;
use alloc::vec::Vec;

use hardwood_format::branch::Child;
use hardwood_format::journal::Extents;
use hardwood_format::seq::Seq;
use hardwood_format::{Malformed, PageNumber};

use super::{Bytes, Db, Error, Layout, Plan, Planted, Row, Under, Value, common, sizes, takes};
use crate::space::Extent;
use crate::system::File;
use hardwood_format::leaf::Limits;

/// A tree being built aside.
#[derive(Debug)]
pub struct Load {
    layout: Layout,
    stamp: Seq,
    /// The rows not yet written, which fit in one leaf together: under the prefix they share, their cells take
    /// `cells` bytes.
    rows: Vec<Row>,
    prefix: usize,
    cells: usize,
    /// The last key of the leaf written last.
    before: Option<Bytes>,
    /// What each leaf written is to its parent.
    leaves: Vec<(Bytes, Under)>,
    /// What it filled of each extent it was given before the one it is filling.
    filled: Vec<Extent>,
    /// The extent it is filling, and how many of its pages it has filled.
    filling: Option<(Extent, u64)>,
}

impl Load {
    /// A load of a tree of `layout`, its pages stamped `stamp`: a number before that of the commit that is to plant
    /// it, and not none.
    ///
    /// # Errors
    ///
    /// [`Error::FieldUnsound`] for a layout no tree may have.
    ///
    /// # Panics
    ///
    /// If `stamp` is none.
    pub fn new(layout: Layout, stamp: Seq) -> Result<Load, Error> {
        assert!(stamp != Seq::NONE, "a page is stamped with a commit");
        if !layout.is_sound() {
            return Err(Error::FieldUnsound);
        }
        Ok(Load {
            layout,
            stamp,
            rows: Vec::new(),
            prefix: 0,
            cells: 0,
            before: None,
            leaves: Vec::new(),
            filled: Vec::new(),
            filling: None,
        })
    }

    /// Fill `extent` from here on. What it filled of the one it was filling is the tree's; if it filled nothing of it,
    /// nothing of it is.
    pub fn give(&mut self, extent: Extent) {
        assert!(extent.1 > 0, "an extent has a page");
        if let Some(((first, _), used)) = self.filling.replace((extent, 0))
            && used > 0
        {
            self.filled.push((first, used));
        }
    }

    /// How many pages it has filled of all it was given.
    #[must_use]
    pub fn pages(&self) -> u64 {
        self.filled.iter().map(|(_, pages)| pages).sum::<u64>() + self.filling.map_or(0, |(_, used)| used)
    }

    /// What it filled of each extent it was given, in the order it was given them.
    fn extents(&self) -> Vec<Extent> {
        let filling = self.filling.filter(|(_, used)| *used > 0).map(|((first, _), used)| (first, used));
        self.filled.iter().copied().chain(filling).collect()
    }
}

impl<F: File> Db<F> {
    /// Put a row after those put before it into a tree being built aside. A leaf it fills is written.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfOrder`] for a key that is not past the last one put; [`Error::ValueLacksField`] for a value too
    /// short for a field the tree keeps a summary of; [`Error::NoRoom`] if a leaf is to be written and what the load
    /// is filling has too little room left; and what the store refuses. The load is then as it was: what a store that
    /// refused wrote of a leaf is in pages the leaf is written into again.
    pub fn load_row(&mut self, load: &mut Load, key: &[u8], value: &[u8]) -> Result<(), Error> {
        let last = load.rows.last().map(|(key, _)| key).or(load.before.as_ref());
        if last.is_some_and(|last| last.as_slice() >= key) {
            return Err(Error::OutOfOrder);
        }
        if !takes(load.layout, value.len() as u64) {
            return Err(Error::ValueLacksField);
        }
        let (size, limits) = (self.store.page_size(), Limits::of(self.store.page_size()));
        let row: Row = (key.to_vec(), Value::Here(value.to_vec()));
        let cell = |row: &Row, prefix: usize| 7 + sizes(&row.0, Some(&row.1), prefix, limits);
        if let Some(first) = load.rows.first() {
            // Rows in order share no more with the first than the row before did.
            let prefix = common(&first.0, key).min(load.prefix);
            let cells = match prefix == load.prefix {
                true => load.cells,
                false => load.rows.iter().map(|row| cell(row, prefix)).sum(),
            };
            if 18 + prefix + cells + cell(&row, prefix) <= size {
                load.cells = cells + cell(&row, prefix);
                load.prefix = prefix;
                load.rows.push(row);
                return Ok(());
            }
            self.write_leaf(load)?;
        }
        load.prefix = key.len().min(limits.prefix);
        load.cells = cell(&row, load.prefix);
        load.rows.push(row);
        Ok(())
    }

    /// Write the branches over what was put into a tree being built aside, and say what is to be planted: none, if
    /// nothing was put. The pages are written and not synced.
    ///
    /// # Errors
    ///
    /// [`Error::NoRoom`] if what the load is filling has too little room left for the last leaf or for the branches,
    /// [`Error::TooDeep`], and what the store refuses. The load is then as [`Db::load_row`] leaves it.
    pub fn loaded(&mut self, load: &mut Load) -> Result<Option<Planted>, Error> {
        if !load.rows.is_empty() {
            self.write_leaf(load)?;
        }
        if load.leaves.is_empty() {
            return Ok(None);
        }
        let (stamp, layout, leaves) = (load.stamp, load.layout, core::mem::take(&mut load.leaves));
        let branches = |db: &mut Self| {
            let (mut top, mut height) = (leaves.clone(), 1u8);
            while top.len() > 1 {
                top = db.write_branches(&top, stamp, layout, true)?;
                height = height.checked_add(1).ok_or(Error::TooDeep)?;
            }
            Ok((top, height))
        };
        let written = self
            .pages_written(&branches)
            .and_then(|pages| self.room(load, pages))
            .and_then(|()| self.filled(load, branches));
        let (mut top, height) = match written {
            Ok(written) => written,
            Err(refused) => {
                load.leaves = leaves;
                return Err(refused);
            }
        };
        let (_, root) = top.pop().expect("a tree with a leaf has a root");
        let mut extents = Vec::new();
        for (first, pages) in load.extents() {
            extents.extend_from_slice(&Extents::one(PageNumber::new(first).ok_or(Malformed::Reserved)?, pages));
        }
        Ok(Some(Planted { root: root.child, height, layout, summary: root.summary, extents }))
    }

    /// Hold a tree built aside to what it says of itself, once its pages are synced: every page read back against the
    /// checksum and the stamp its parent holds, each key or value in pages of its own against its hash, and every page
    /// of every extent it names a page of it, once.
    ///
    /// # Errors
    ///
    /// What a page that is not what its parent says answers, as [`Db::verify`] does, and [`Error::NotTheTree`] if its
    /// pages are not those of its extents.
    pub fn hold_to(&mut self, planted: &Planted) -> Result<(), Error> {
        let mut pages = Vec::new();
        self.pages_under(&planted.root, planted.height, &mut pages)?;
        pages.sort_unstable();
        let mut named: Vec<Extent> = planted.extents().collect();
        named.sort_unstable();
        // Each page once, and in the extents with none of theirs left over.
        let mut at = named.iter().flat_map(|(first, pages)| *first..first + pages);
        let whole = pages.iter().flat_map(|(first, pages)| *first..first + pages).all(|page| at.next() == Some(page));
        if whole && at.next().is_none() { Ok(()) } else { Err(Error::NotTheTree(Malformed::Reserved)) }
    }

    /// The pages of a subtree, each read back and held to its parent, and the runs of what it spills, each held to its
    /// hash.
    fn pages_under(&mut self, child: &Child, level: u8, into: &mut Vec<Extent>) -> Result<(), Error> {
        let (spills, children) = self.parts(child, level)?;
        into.push((child.page.get(), 1));
        for spill in &spills {
            self.spilled(spill)?;
            into.extend(self.extents(spill)?);
        }
        for child in &children {
            self.pages_under(child, level - 1, into)?;
        }
        Ok(())
    }

    /// Write the rows a load holds as one leaf.
    fn write_leaf(&mut self, load: &mut Load) -> Result<(), Error> {
        let fence = match &load.before {
            // The shortest key past every key of the leaf before and not past any of this one.
            Some(before) => load.rows[0].0[..common(before, &load.rows[0].0) + 1].to_vec(),
            None => Vec::new(),
        };
        let (stamp, layout, rows) = (load.stamp, load.layout, core::mem::take(&mut load.rows));
        let leaf = |db: &mut Self| db.write_leaves(&rows, &fence, stamp, layout, true);
        let written =
            self.pages_written(&leaf).and_then(|pages| self.room(load, pages)).and_then(|()| self.filled(load, leaf));
        match written {
            Ok(written) => {
                assert_eq!(written.len(), 1, "rows that fit in a leaf are written as one");
                load.leaves.extend(written);
                load.before = rows.last().map(|(key, _)| key.clone());
                Ok(())
            }
            Err(refused) => {
                load.rows = rows;
                Err(refused)
            }
        }
    }

    /// How many pages one after another `write` writes, counted and not written.
    fn pages_written<T>(&mut self, write: &dyn Fn(&mut Self) -> Result<T, Error>) -> Result<u64, Error> {
        let was = core::mem::replace(&mut self.plan, Plan { counting: true, ..Plan::default() });
        let counted = write(self);
        let plan = core::mem::replace(&mut self.plan, was);
        counted.map(|_| plan.count + plan.values.iter().sum::<u64>())
    }

    /// Whether what a load is filling has room for `pages` more pages one after another.
    fn room(&self, load: &Load, pages: u64) -> Result<(), Error> {
        match load.filling {
            Some(((_, has), used)) if has - used >= pages => Ok(()),
            _ => Err(Error::NoRoom { pages }),
        }
    }

    /// What `write` writes, into what a load is filling, which has room for it.
    fn filled<T>(&mut self, load: &mut Load, write: impl FnOnce(&mut Self) -> Result<T, Error>) -> Result<T, Error> {
        let ((first, has), used) = load.filling.expect("it has room");
        let plan = Plan { runs: vec![(first + used, has - used)], staging: true, ..Plan::default() };
        let was = core::mem::replace(&mut self.plan, plan);
        let written = write(self);
        let plan = core::mem::replace(&mut self.plan, was);
        // What was refused is written again where it was begun.
        if written.is_ok() {
            let left = plan.runs.first().map_or(0, |(_, left)| *left);
            load.filling = Some(((first, has), has - left));
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use alloc::rc::Rc;
    use alloc::vec::Vec;
    use core::cell::Cell;
    use core::ops::Bound;

    use super::*;
    use crate::system::Fault;
    use crate::tree::{At, Node, weight};

    const SIZE: usize = 4096;

    /// A file in memory.
    #[derive(Default)]
    struct Memory(Vec<u8>);

    impl File for Memory {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn copy_out(&self, at: u64, into: &mut [u8]) -> Result<(), Fault> {
            if let Some(fault) = Fault::past_the_end(at, into.len(), self.len()) {
                return Err(fault);
            }
            into.copy_from_slice(&self.0[at as usize..at as usize + into.len()]);
            Ok(())
        }

        fn write(&mut self, at: u64, bytes: &[u8]) -> Result<(), Fault> {
            if let Some(fault) = Fault::past_the_end(at, bytes.len(), self.len()) {
                return Err(fault);
            }
            self.0[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }

        fn grow(&mut self, len: u64) -> Result<(), Fault> {
            self.0.resize(self.0.len().max(len as usize), 0);
            Ok(())
        }

        fn sync(&mut self) -> Result<(), Fault> {
            Ok(())
        }
    }

    /// A file in memory that refuses the next write once it is told to.
    struct Refusing {
        file: Memory,
        refuse: Rc<Cell<bool>>,
    }

    impl File for Refusing {
        fn len(&self) -> u64 {
            self.file.len()
        }

        fn copy_out(&self, at: u64, into: &mut [u8]) -> Result<(), Fault> {
            self.file.copy_out(at, into)
        }

        fn write(&mut self, at: u64, bytes: &[u8]) -> Result<(), Fault> {
            match self.refuse.replace(false) {
                true => Err(Fault::PastTheEnd { at, len: bytes.len() as u64, file: self.len() }),
                false => self.file.write(at, bytes),
            }
        }

        fn grow(&mut self, len: u64) -> Result<(), Fault> {
            self.file.grow(len)
        }

        fn sync(&mut self) -> Result<(), Fault> {
            self.file.sync()
        }
    }

    /// A database in memory with nothing in it, and `rows` built aside in an extent held out for them.
    fn built(rows: &[(Vec<u8>, Vec<u8>)]) -> (Db<Memory>, Planted) {
        let mut db = Db::create(Memory::default(), SIZE as u32, *b"a database's own").expect("it is made");
        let room = sized(4000, 400);
        let first = db.leasable(room);
        db.hold_out(&[(first, room)]).expect("it is held out");
        let mut load = Load::new(Layout::default(), Seq::new(0, 1)).expect("the layout is sound");
        load.give((first, room));
        for (key, value) in rows {
            db.load_row(&mut load, key, value).expect("it is loaded");
        }
        let planted = db.loaded(&mut load).expect("it is written").expect("it has rows");
        (db, planted)
    }

    /// `full`, or `miri` under Miri, where each row loaded costs about two seconds, most of it the checksums of the pages
    /// it fills: as many as run every path the test takes, which is what Miri looks at, with every size left to the run
    /// without it.
    const fn sized(full: u64, miri: u64) -> u64 {
        if cfg!(miri) { miri } else { full }
    }

    /// Rows of keys that share prefixes of many lengths, a quarter of them each, and of values of every length about
    /// what a cell holds.
    fn rows(count: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..count)
            .map(|n| {
                let shared = [0, 7, 90, 300][(n * 4 / count) as usize];
                let key = [alloc::vec![b's'; shared], alloc::format!("{n:07}").into_bytes()].concat();
                let len = [0, 1, 30, 200, 900, 1023, 1024, 1025, 9000][(n % 9) as usize];
                (key, alloc::vec![n as u8; len])
            })
            .collect::<alloc::collections::BTreeMap<_, _>>()
            .into_iter()
            .collect()
    }

    /// The nodes of each level of a subtree, the lowest first.
    fn levels(db: &mut Db<Memory>, child: &Child, level: u8, into: &mut Vec<Vec<Node>>) {
        let node = db.load(child, level).expect("it is read");
        if let Node::Branch(entries, _) = &node {
            for (_, below) in entries.iter() {
                let Node::Page(below) = below else { panic!("a branch read has pages under it") };
                levels(db, below, level - 1, into);
            }
        }
        into[usize::from(level) - 1].push(node);
    }

    /// Each leaf holds every row it can: with the first row of the leaf after it, it would weigh more than a page.
    /// And each branch every entry it can.
    #[test]
    fn every_page_but_the_last_of_its_level_holds_as_much_as_fits() {
        for count in [1, 2, sized(700, 40), sized(5000, 120)] {
            let (mut db, planted) = built(&rows(count));
            let mut nodes = alloc::vec![Vec::new(); usize::from(planted.height)];
            levels(&mut db, &planted.root, planted.height, &mut nodes);
            for (level, nodes) in nodes.iter().enumerate() {
                for pair in nodes.windows(2) {
                    let with_the_next = match (&pair[0], &pair[1]) {
                        (Node::Leaf(rows, _), Node::Leaf(next, _)) => {
                            let rows = rows.iter().chain(next.first()).cloned().collect();
                            Node::Leaf(Rc::new(rows), Vec::new())
                        }
                        (Node::Branch(entries, _), Node::Branch(next, _)) => {
                            let entries = entries.iter().chain(next.first()).cloned().collect();
                            Node::Branch(Rc::new(entries), Vec::new())
                        }
                        _ => panic!("a level is of one kind"),
                    };
                    assert!(weight(&with_the_next, SIZE, 0) > SIZE, "{count} rows: a page at level {level} has room");
                }
            }
            assert_eq!(nodes.last().map(Vec::len), Some(1), "{count} rows: one root");
            // What a branch says of each leaf after the first is the shortest key past the leaf before.
            let leaves = nodes[0].iter().map(|leaf| match leaf {
                Node::Leaf(rows, _) => (rows[0].0.clone(), rows[rows.len() - 1].0.clone()),
                _ => panic!("the lowest level is of leaves"),
            });
            let leaves: Vec<_> = leaves.collect();
            let said = nodes.get(1).into_iter().flatten().flat_map(|branch| match branch {
                Node::Branch(entries, _) => entries.iter().map(|(key, _)| key.clone()).collect::<Vec<_>>(),
                _ => panic!("the level over leaves is of branches"),
            });
            let mut shortest = 0;
            for (pair, said) in leaves.windows(2).zip(said.skip(1)) {
                let ((_, before), (first, _)) = (&pair[0], &pair[1]);
                if !said.is_empty() {
                    assert_eq!(said, first[..common(before, first) + 1].to_vec(), "{count} rows");
                    shortest += 1;
                }
            }
            assert!(count < 5000 || shortest > 10, "{count} rows: {shortest} keys of leaves said");
        }
    }

    /// What a load writes past what it was given is refused, and none of it goes where it was not given room: a write
    /// is counted before it is made, and this is what holds if the count falls short.
    #[test]
    fn a_load_writes_nothing_past_what_it_was_given() {
        let mut db = Db::create(Memory::default(), SIZE as u32, *b"a database's own").expect("it is made");
        let first = db.leasable(10);
        db.hold_out(&[(first, 10)]).expect("it is held out");
        let mut load = Load::new(Layout::default(), Seq::new(0, 1)).expect("the layout is sound");
        load.give((first, 1));
        let rows: Vec<Row> = alloc::vec![(b"k".to_vec(), Value::Here(alloc::vec![7; 9000]))];
        let (stamp, layout) = (load.stamp, load.layout);
        let written = db.filled(&mut load, |db| db.write_leaves(&rows, &[], stamp, layout, true));
        assert!(matches!(written, Err(Error::NoRoom { .. })), "{written:?}");
        assert_eq!(load.pages(), 0);
    }

    /// Rows that fill a leaf to its last byte are one leaf; with one byte more they are two.
    #[test]
    fn rows_that_fill_a_leaf_to_its_last_byte_are_one_leaf() {
        let rows = |count: u8, last: usize| -> Vec<(Vec<u8>, Vec<u8>)> {
            let len = |n: u8| if n + 1 == count { last } else { 300 };
            (0..count).map(|n| (alloc::vec![b'a' + n], alloc::vec![n; len(n)])).collect()
        };
        let weighs = |rows: &[(Vec<u8>, Vec<u8>)]| {
            let rows = rows.iter().map(|(key, value)| (key.clone(), Value::Here(value.clone()))).collect();
            weight(&Node::Leaf(Rc::new(rows), Vec::new()), SIZE, 0)
        };
        // A leaf weighs more with each byte of its last value, so the last length that fills it is searched by halves.
        let (count, last) = (1..20u8)
            .find_map(|count| {
                let fills = (0..1000).collect::<Vec<usize>>().partition_point(|&last| weighs(&rows(count, last)) < SIZE);
                (fills < 1000 && weighs(&rows(count, fills)) == SIZE).then_some((count, fills))
            })
            .expect("some rows fill a leaf exactly");
        assert_eq!(built(&rows(count, last)).1.height, 1, "{count} rows, the last of {last} bytes");
        assert!(weighs(&rows(count, last + 1)) > SIZE);
        assert_eq!(built(&rows(count, last + 1)).1.height, 2, "{count} rows, the last of {} bytes", last + 1);
    }

    /// A load whose store refuses a write is as it was: the row given again goes on, and the tree planted is its rows,
    /// held to its pages and the extents it names.
    #[test]
    fn a_load_whose_write_is_refused_is_as_it_was() {
        let refuse = Rc::new(Cell::new(false));
        let file = Refusing { file: Memory::default(), refuse: Rc::clone(&refuse) };
        let mut db = Db::create(file, SIZE as u32, *b"a database's own").expect("it is made");
        let room = sized(4000, 400);
        let first = db.leasable(room);
        db.hold_out(&[(first, room)]).expect("it is held out");
        let mut load = Load::new(Layout::default(), Seq::new(0, 1)).expect("the layout is sound");
        load.give((first, room));
        // Under Miri fewer rows, refused more often for as many refusals.
        let (rows, every) = (rows(sized(1500, 120)), sized(37, 3) as usize);
        let mut refused = 0;
        for (n, (key, value)) in rows.iter().enumerate() {
            // The next write the load makes, whatever it is of, is refused.
            refuse.set(refuse.get() || n % every == 0);
            while db.load_row(&mut load, key, value).is_err() {
                refused += 1;
            }
        }
        refuse.set(true);
        let planted = loop {
            match db.loaded(&mut load) {
                Ok(planted) => break planted.expect("it has rows"),
                Err(_) => refused += 1,
            }
        };
        assert!(refused > 20, "{refused} refused");
        assert_eq!(db.hold_to(&planted), Ok(()));
        db.begin().expect("no write is open");
        db.plant(b"t", &planted).expect("it is planted");
        let all = (Bound::Unbounded, Bound::Unbounded);
        assert!(db.scan(At::Writing, b"t", &all, false, usize::MAX) == Ok(rows));
    }

    /// A tree built aside is held to its pages and to the extents it names: one page more or less of them, a page that
    /// is not what its parent says, or a value that is not what its hash says, and it is refused.
    #[test]
    fn a_tree_built_aside_is_held_to_its_pages_and_its_extents() {
        let rows = rows(sized(1500, 100));
        let (mut db, planted) = built(&rows);
        assert_eq!(db.hold_to(&planted), Ok(()));
        let (first, pages) = planted.extents().next().expect("it lies somewhere");
        let first = PageNumber::new(first).expect("it is a page");
        for named in [pages - 1, pages + 1] {
            let extents = Extents::one(first, named).to_vec();
            let named = Planted { extents, ..planted.clone() };
            assert_eq!(db.hold_to(&named), Err(Error::NotTheTree(Malformed::Reserved)), "{named:?}");
        }
        // A value's page, written over.
        let mut spilled = Vec::new();
        db.pages_under(&planted.root, planted.height, &mut spilled).expect("it is read");
        let (value, _) = spilled.iter().find(|(_, pages)| *pages > 1).copied().expect("a value spills");
        db.store_mut().write_spilled(PageNumber::new(value).expect("a page"), &[0xEE; 10]).expect("it is written");
        assert_eq!(db.hold_to(&planted), Err(Error::NotTheTree(Malformed::Reserved)), "a value");
        // The root, written over.
        let (mut db, planted) = built(&rows);
        db.store_mut().write_spilled(planted.root.page, &[0xEE; SIZE]).expect("it is written");
        assert!(matches!(db.hold_to(&planted), Err(Error::Store(_))), "a page");
    }

    /// What a load was given and filled nothing of is no part of it.
    #[test]
    fn an_extent_given_and_not_filled_is_no_part_of_the_tree() {
        let mut db = Db::create(Memory::default(), SIZE as u32, *b"a database's own").expect("it is made");
        let half = sized(1000, 100);
        let first = db.leasable(2 * half);
        db.hold_out(&[(first, 2 * half)]).expect("it is held out");
        let mut load = Load::new(Layout::default(), Seq::new(0, 1)).expect("the layout is sound");
        load.give((first, half));
        load.give((first + half, half));
        for (key, value) in rows(sized(300, 30)) {
            db.load_row(&mut load, &key, &value).expect("it is loaded");
        }
        let planted = db.loaded(&mut load).expect("it is written").expect("it has rows");
        let extents: Vec<_> = planted.extents().collect();
        assert_eq!(extents.len(), 1);
        assert_eq!(extents[0].0, first + half);
        assert_eq!(db.hold_to(&planted), Ok(()));
    }

    /// A write plants a tree whose root is stamped before it and lies in what it names, and no other.
    #[test]
    fn a_plant_is_refused_a_root_stamped_at_or_after_its_commit_or_outside_its_extents() {
        let many = sized(900, 60);
        let rows = rows(many);
        let (mut db, planted) = built(&rows);
        db.begin().expect("no write is open");
        let now = db.making();
        let later = now.next().expect("a number follows");
        let (first, pages) = planted.extents().next().expect("it lies somewhere");
        let past = Extents::one(PageNumber::new(first + pages).expect("a page"), 3).to_vec();
        let stamped = |stamp: Seq| Planted { root: Child { stamp, ..planted.root }, ..planted.clone() };
        for (bad, why) in [
            (stamped(Seq::NONE), "stamped at none"),
            (stamped(now), "stamped at its commit"),
            (stamped(later), "stamped after it"),
            (Planted { extents: past, ..planted.clone() }, "outside what it names"),
        ] {
            assert_eq!(db.plant(b"t", &bad), Err(Error::NotTheTree(Malformed::Reserved)), "{why}");
            assert_eq!(db.trees(At::Writing).map(|trees| trees.len()), Ok(0), "{why}: the write is as it was");
        }
        let layout =
            Layout { sum: Some(hardwood_format::catalog::Field { at: 0, width: 9 }), least_and_greatest: None };
        assert_eq!(db.plant(b"t", &Planted { layout, ..planted.clone() }), Err(Error::FieldUnsound));
        assert_eq!(db.plant(b"t", &planted), Ok(()));
        assert_eq!(db.count(At::Writing, b"t", &(Bound::Unbounded, Bound::Unbounded)), Ok(many));
    }
}
