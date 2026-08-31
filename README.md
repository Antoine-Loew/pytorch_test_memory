So two things to remember from this.
This folder Started because I was thinking that Pytorch_geometric was blowing up the memory If I was using the method to go from in_memory to on_disk_memory when I was using sevennet dataset.
Turn out multiple problem are weird. PyG making copy when using get, and using the to_ondisk methods populating a list, which lead to a 10% memory increase useless.

The worse being sevennet using 'Drop_info' but is never called because settle in the __get_item__ is never used. so this led to  something like 2.4x memory usage increase, that  I corrected in some of the development of sevennet_ligthining but never pushed anywhere.

conclusion : idc